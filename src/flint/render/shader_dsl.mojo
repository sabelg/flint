"""Phase 1 (`V16`): Pure-Mojo Typed GPU Shader eDSL (`shader_dsl.mojo`).

Replaces external HLSL / Slang + DXC / shaderc C++ toolchains with zero-overhead
Mojo 1.2 operator-overloaded GPU expression types (`GpuF32`, `GpuU32`, `GpuBool`,
`GpuVec2`, `GpuVec3`, `GpuVec4`, `GpuMat4`), typed `BufferRef[StrideWords]` &
`BindlessTex2D` resource handles, structured control flow (`if_then` / `loop`),
and compile-time `[PERM: Bool]` shader permutation specialization emitting
SPIR-V 1.5 directly through `AaaSpirvModule`.
"""
from std.collections import Dict
from std.math import floor, isfinite, max, min
from std.memory import bitcast
from std.utils import StaticTuple
from flint.core.math import Vec3
from flint.ui.tweaks import TweakPanel
from flint.render.spirv import (
    AaaSpirvModule,
    IMAGE_FORMAT_RGBA16F,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_CONVERT_F_TO_S,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    emit,
)

# Full 16-bit bindless texture slot constants (lifting the legacy 8-bit 0..254 cap).
comptime BINDLESS_TEX_NONE_U16: UInt32 = 0xFFFF
comptime BINDLESS_MAX_SLOTS: UInt32 = 4096

# Typed 16-float ShaderParamBlock constants & BIND_AAA_GLOBALS layout.
comptime SHADER_PARAM_MAX_FLOATS: Int = 16
comptime SHADER_PARAM_MAX_SLOTS: Int = 16
comptime SHADER_PARAM_KIND_FLOAT: Int = 0
comptime SHADER_PARAM_KIND_VEC3: Int = 1
comptime SHADER_PARAM_KIND_COLOR: Int = 2
comptime AAA_GLOBALS_AUDIO_TELEMETRY_WORD: Int = 3816  # 16 audio telemetry floats (`u_audio[4]`) [3816..3831]
comptime AAA_GLOBALS_SHADER_PARAMS_MASK_WORD: Int = 3839
comptime AAA_GLOBALS_SHADER_PARAMS_WORD: Int = 3840  # 16 custom shader slots x 16 floats [3840..4095]

comptime _PARAM_MODE_CONST: Int = 0
comptime _PARAM_MODE_SPIRV_GLOBALS: Int = 1
comptime _PARAM_MODE_IR_CAPTURE: Int = 2


struct _ShaderDslHost(Movable):
    """Heap-pinned `ShaderDsl` backend recording directly into `ShaderIrBuilder`/`ShaderIrGraph`.
    `mod` MUST stay field 0 so explicit raw `AaaSpirvModule` escape-hatch callers (e.g. ray-query
    shaders like `aaa_pathtrace.mojo`) remain pointer-compatible via `dsl.mod_addr` / `dsl.raw_module()`."""
    var mod: AaaSpirvModule
    var ir: ShaderIrBuilder
    var ir_only: Bool
    var used_raw_escape: Bool
    var ir_header: List[ShaderIrInst]
    var ir_consts: List[ShaderIrInst]
    var const_f32_ids: Dict[UInt32, UInt32]
    var const_u32_ids: Dict[UInt32, UInt32]
    var const_bool_ids: StaticTuple[UInt32, 2]
    var buf_id_to_binding: Dict[Int, Int]
    var lds_var_to_id: Dict[Int, UInt32]
    var img_var_to_binding: Dict[Int, Int]

    def __init__(
        out self,
        exec_model: UInt32 = MODEL_GL_COMPUTE,
        group_width: Int = 8,
        group_height: Int = 8,
        push_words: Int = 16,
        enable_bindless: Bool = False,
        enable_ray_query: Bool = False,
        early_depth: Bool = True,
        enable_subgroups: Bool = False,
        enable_storage_image_formats: Bool = False,
        ir_only: Bool = True,
    ):
        self.mod = AaaSpirvModule(
            exec_model=exec_model,
            group_width=group_width,
            group_height=group_height,
            push_words=push_words,
            enable_bindless=enable_bindless,
            enable_ray_query=enable_ray_query,
            early_depth=early_depth,
            enable_subgroups=enable_subgroups,
            enable_storage_image_formats=enable_storage_image_formats,
        )
        var sk = IR_STAGE_COMPUTE
        if exec_model == MODEL_VERTEX:
            sk = IR_STAGE_VERTEX
        elif exec_model == MODEL_FRAGMENT:
            sk = IR_STAGE_FRAGMENT
        self.ir = ShaderIrBuilder(
            "shader",
            stage_kind=sk,
            workgroup_x=max(1, group_width),
            workgroup_y=max(1, group_height),
            workgroup_z=1,
            push_words=max(0, push_words),
        )
        self.ir.graph.direct_authored = True
        if enable_ray_query:
            self.ir.graph.is_portable = False
            self.ir.graph.non_portable_reason = String("ray_query")
        self.ir_only = ir_only
        self.used_raw_escape = False
        self.ir_header = List[ShaderIrInst]()
        self.ir_consts = List[ShaderIrInst]()
        self.const_f32_ids = Dict[UInt32, UInt32]()
        self.const_u32_ids = Dict[UInt32, UInt32]()
        self.const_bool_ids = StaticTuple[UInt32, 2](0, 0)
        self.buf_id_to_binding = Dict[Int, Int]()
        self.lds_var_to_id = Dict[Int, UInt32]()
        self.img_var_to_binding = Dict[Int, Int]()

    @always_inline
    def _record(mut self, inst: ShaderIrInst):
        self.ir.graph.insts.append(inst.copy())

    @always_inline
    def _alloc_ir_id(mut self) -> UInt32:
        return self.ir._alloc_id()

    def float(mut self, val: Float32) -> UInt32:
        var bits = bitcast[DType.uint32](val)
        var existing = self.const_f32_ids.get(bits)
        if existing:
            return existing.value()
        var id = self._alloc_ir_id() if self.ir_only else self.mod.float(val)
        self.const_f32_ids[bits] = id
        self.ir_consts.append(
            ShaderIrInst.make(IR_OP_CONST_F32, result_id=id, result_type=IR_TYPE_F32, const_u32=bits, const_f32=val)
        )
        return id

    def uint(mut self, val: UInt32) -> UInt32:
        var existing = self.const_u32_ids.get(val)
        if existing:
            return existing.value()
        var id = self._alloc_ir_id() if self.ir_only else self.mod.uint(val)
        self.const_u32_ids[val] = id
        self.ir_consts.append(
            ShaderIrInst.make(IR_OP_CONST_U32, result_id=id, result_type=IR_TYPE_U32, const_u32=val)
        )
        return id

    def logical_and(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.logical_and(a, b)
        self._record(ShaderIrInst.make(IR_OP_LOGICAL_AND, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def logical_or(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.logical_or(a, b)
        self._record(ShaderIrInst.make(IR_OP_LOGICAL_OR, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def logical_not(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.logical_not(a)
        self._record(ShaderIrInst.make(IR_OP_LOGICAL_NOT, result_id=id, result_type=IR_TYPE_BOOL, a=a))
        return id

    def iadd(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.iadd(a, b)
        self._record(ShaderIrInst.make(IR_OP_IADD, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def isub(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.isub(a, b)
        self._record(ShaderIrInst.make(IR_OP_ISUB, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def imul(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.imul(a, b)
        self._record(ShaderIrInst.make(IR_OP_IMUL, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def udiv(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.udiv(a, b)
        self._record(ShaderIrInst.make(IR_OP_UDIV, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def umod(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.umod(a, b)
        self._record(ShaderIrInst.make(IR_OP_UMOD, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def bit_and(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.bit_and(a, b)
        self._record(ShaderIrInst.make(IR_OP_BIT_AND, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def bit_or(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.bit_or(a, b)
        self._record(ShaderIrInst.make(IR_OP_BIT_OR, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def bit_xor(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.bit_xor(a, b)
        self._record(ShaderIrInst.make(IR_OP_BIT_XOR, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def shl(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.shl(a, b)
        self._record(ShaderIrInst.make(IR_OP_SHL, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def shr(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.shr(a, b)
        self._record(ShaderIrInst.make(IR_OP_SHR, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def umin(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.umin(a, b)
        self._record(ShaderIrInst.make(IR_OP_UMIN, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def umax(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.umax(a, b)
        self._record(ShaderIrInst.make(IR_OP_UMAX, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def ieq(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.ieq(a, b)
        self._record(ShaderIrInst.make(IR_OP_IEQ, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def ine(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.ine(a, b)
        self._record(ShaderIrInst.make(IR_OP_INE, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def ult(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.ult(a, b)
        self._record(ShaderIrInst.make(IR_OP_ULT, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def uge(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.uge(a, b)
        self._record(ShaderIrInst.make(IR_OP_UGE, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def float_from_uint(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.float_from_uint(a)
        self._record(ShaderIrInst.make(IR_OP_U_TO_F, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def bitcast_float(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.bitcast_float(a)
        self._record(ShaderIrInst.make(IR_OP_BITCAST_F32, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def bitcast_uint(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.bitcast_uint(a)
        self._record(ShaderIrInst.make(IR_OP_BITCAST_U32, result_id=id, result_type=IR_TYPE_U32, a=a))
        return id

    def pack_f16x2(mut self, x: UInt32, y: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.pack_f16x2(x, y)
        self._record(ShaderIrInst.make(IR_OP_PACK_F16X2, result_id=id, result_type=IR_TYPE_U32, a=x, b=y))
        return id

    def unpack_f16x2(mut self, packed: UInt32) -> Tuple[UInt32, UInt32]:
        var v2_id = self._alloc_ir_id() if self.ir_only else self.mod.unpack_half2x16(packed)
        self._record(ShaderIrInst.make(IR_OP_UNPACK_F16X2, result_id=v2_id, result_type=IR_TYPE_VEC2, a=packed))
        return (self.extract_f(v2_id, 0), self.extract_f(v2_id, 1))

    def uint_from_float(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.uint_from_float(a)
        self._record(ShaderIrInst.make(IR_OP_F_TO_U, result_id=id, result_type=IR_TYPE_U32, a=a))
        return id

    def saturate_uint(mut self, a: UInt32) -> UInt32:
        var zero = self.float(0.0)
        var clamped = self.nmax(a, zero)
        return self.uint_from_float(clamped)

    def fneg(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fneg(a)
        self._record(ShaderIrInst.make(IR_OP_FNEG, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fadd(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fadd(a, b)
        self._record(ShaderIrInst.make(IR_OP_FADD, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fsub(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fsub(a, b)
        self._record(ShaderIrInst.make(IR_OP_FSUB, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fmul(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fmul(a, b)
        self._record(ShaderIrInst.make(IR_OP_FMUL, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fdiv(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fdiv(a, b)
        self._record(ShaderIrInst.make(IR_OP_FDIV, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fma(mut self, a: UInt32, b: UInt32, c: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fma(a, b, c)
        self._record(ShaderIrInst.make(IR_OP_FMA, result_id=id, result_type=IR_TYPE_F32, a=a, b=b, c=c))
        return id

    def fabs(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fabs(a)
        self._record(ShaderIrInst.make(IR_OP_FABS, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fsqrt(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fsqrt(a)
        self._record(ShaderIrInst.make(IR_OP_SQRT, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def inverse_sqrt(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.inverse_sqrt(a)
        self._record(ShaderIrInst.make(IR_OP_RSQRT, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fsin(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fsin(a)
        self._record(ShaderIrInst.make(IR_OP_SIN, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fcos(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fcos(a)
        self._record(ShaderIrInst.make(IR_OP_COS, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fatan2(mut self, y: UInt32, x: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fatan2(y, x)
        self._record(ShaderIrInst.make(IR_OP_ATAN2, result_id=id, result_type=IR_TYPE_F32, a=y, b=x))
        return id

    def exp2(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.exp2(a)
        self._record(ShaderIrInst.make(IR_OP_EXP2, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def log2(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.log2(a)
        self._record(ShaderIrInst.make(IR_OP_LOG2, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fpow(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fpow(a, b)
        self._record(ShaderIrInst.make(IR_OP_POW, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def ffloor(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.ffloor(a)
        self._record(ShaderIrInst.make(IR_OP_FLOOR, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def fract(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fract(a)
        self._record(ShaderIrInst.make(IR_OP_FRACT, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def nmin(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.nmin(a, b)
        self._record(ShaderIrInst.make(IR_OP_FMIN, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def nmax(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.nmax(a, b)
        self._record(ShaderIrInst.make(IR_OP_FMAX, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def nclamp(mut self, x: UInt32, lo: UInt32, hi: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.nclamp(x, lo, hi)
        self._record(ShaderIrInst.make(IR_OP_FCLAMP, result_id=id, result_type=IR_TYPE_F32, a=x, b=lo, c=hi))
        return id

    def flt(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.flt(a, b)
        self._record(ShaderIrInst.make(IR_OP_FLT, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def fgt(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fgt(a, b)
        self._record(ShaderIrInst.make(IR_OP_FGT, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def fge(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fge(a, b)
        self._record(ShaderIrInst.make(IR_OP_FGE, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def fle(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fle(a, b)
        self._record(ShaderIrInst.make(IR_OP_FLE, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def select_f(mut self, c: UInt32, yes: UInt32, no: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.select_f(c, yes, no)
        self._record(ShaderIrInst.make(IR_OP_SELECT_F32, result_id=id, result_type=IR_TYPE_F32, a=c, b=yes, c=no))
        return id

    def select_u(mut self, c: UInt32, yes: UInt32, no: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.select_u(c, yes, no)
        self._record(ShaderIrInst.make(IR_OP_SELECT_U32, result_id=id, result_type=IR_TYPE_U32, a=c, b=yes, c=no))
        return id

    def vec2(mut self, x: UInt32, y: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.vec2(x, y)
        self._record(ShaderIrInst.make(IR_OP_CONSTRUCT_VEC2, result_id=id, result_type=IR_TYPE_VEC2, a=x, b=y))
        return id

    def vec3(mut self, x: UInt32, y: UInt32, z: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.vec3(x, y, z)
        self._record(ShaderIrInst.make(IR_OP_CONSTRUCT_VEC3, result_id=id, result_type=IR_TYPE_VEC3, a=x, b=y, c=z))
        return id

    def vec4(mut self, x: UInt32, y: UInt32, z: UInt32, w: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.vec4(x, y, z, w)
        self._record(ShaderIrInst.make(IR_OP_CONSTRUCT_VEC4, result_id=id, result_type=IR_TYPE_VEC4, a=x, b=y, c=z, d=w))
        return id

    def uvec2(mut self, x: UInt32, y: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.uvec2(x, y)
        self._record(ShaderIrInst.make(IR_OP_CONSTRUCT_UVEC2, result_id=id, result_type=IR_TYPE_UVEC2, a=x, b=y))
        return id

    def extract_f(mut self, v: UInt32, comp: Int) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.extract_f(v, comp)
        self._record(ShaderIrInst.make(IR_OP_EXTRACT, result_id=id, result_type=IR_TYPE_F32, a=v, const_u32=UInt32(comp)))
        return id

    def extract_u(mut self, v: UInt32, comp: Int) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.extract_u(v, comp)
        self._record(ShaderIrInst.make(IR_OP_EXTRACT, result_id=id, result_type=IR_TYPE_U32, a=v, const_u32=UInt32(comp)))
        return id

    def fvar(mut self, init_id: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fvar(init_id)
        self.ir_header.append(ShaderIrInst.make(IR_OP_VAR_F32, result_id=id, result_type=IR_TYPE_F32))
        self._record(ShaderIrInst.make(IR_OP_STORE_VAR, a=id, b=init_id))
        return id

    def uvar(mut self, init_id: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.uvar(init_id)
        self.ir_header.append(ShaderIrInst.make(IR_OP_VAR_U32, result_id=id, result_type=IR_TYPE_U32))
        self._record(ShaderIrInst.make(IR_OP_STORE_VAR, a=id, b=init_id))
        return id

    def load_f(mut self, var_id: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.load_f(var_id)
        self._record(ShaderIrInst.make(IR_OP_LOAD_VAR, result_id=id, result_type=IR_TYPE_F32, a=var_id))
        return id

    def load_u(mut self, var_id: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.load_u(var_id)
        self._record(ShaderIrInst.make(IR_OP_LOAD_VAR, result_id=id, result_type=IR_TYPE_U32, a=var_id))
        return id

    def store(mut self, var_id: UInt32, val_id: UInt32):
        if not self.ir_only:
            self.mod.store(var_id, val_id)
        self._record(ShaderIrInst.make(IR_OP_STORE_VAR, a=var_id, b=val_id))

    def buffer(mut self, binding: Int, set: Int = 0) -> UInt32:
        var bid = UInt32(binding) if self.ir_only else self.mod.buffer(binding, set)
        self.buf_id_to_binding[Int(bid)] = binding
        var found = False
        for i in range(len(self.ir.graph.buffers)):
            if self.ir.graph.buffers[i].binding == binding:
                found = True
                break
        if not found:
            _ = self.ir.add_storage_buffer(binding, "buf_" + String(binding), IR_TYPE_U32, False)
        return bid

    def load_word(mut self, buf_id: UInt32, word_idx: UInt32) -> UInt32:
        var binding = self.buf_id_to_binding.get(Int(buf_id)).or_else(Int(buf_id))
        var id = self._alloc_ir_id() if self.ir_only else self.mod.load_word(buf_id, word_idx)
        self._record(ShaderIrInst.make(IR_OP_STORAGE_LOAD_U32, result_id=id, result_type=IR_TYPE_U32, a=word_idx, const_u32=UInt32(binding)))
        return id

    def load_float(mut self, buf_id: UInt32, word_idx: UInt32) -> UInt32:
        var binding = self.buf_id_to_binding.get(Int(buf_id)).or_else(Int(buf_id))
        var id = self._alloc_ir_id() if self.ir_only else self.mod.load_float(buf_id, word_idx)
        self._record(ShaderIrInst.make(IR_OP_STORAGE_LOAD_F32, result_id=id, result_type=IR_TYPE_F32, a=word_idx, const_u32=UInt32(binding)))
        return id

    def store_word(mut self, buf_id: UInt32, word_idx: UInt32, val: UInt32):
        var binding = self.buf_id_to_binding.get(Int(buf_id)).or_else(Int(buf_id))
        if not self.ir_only:
            self.mod.store_word(buf_id, word_idx, val)
        self._record(ShaderIrInst.make(IR_OP_STORAGE_STORE_U32, a=word_idx, b=val, const_u32=UInt32(binding)))

    def store_float(mut self, buf_id: UInt32, word_idx: UInt32, val: UInt32):
        var binding = self.buf_id_to_binding.get(Int(buf_id)).or_else(Int(buf_id))
        if not self.ir_only:
            self.mod.store_float(buf_id, word_idx, val)
        self._record(ShaderIrInst.make(IR_OP_STORAGE_STORE_F32, a=word_idx, b=val, const_u32=UInt32(binding)))

    def atomic_add_word(mut self, buf_id: UInt32, word_idx: UInt32, delta: UInt32) -> UInt32:
        var binding = self.buf_id_to_binding.get(Int(buf_id)).or_else(Int(buf_id))
        var id = self._alloc_ir_id() if self.ir_only else self.mod.atomic_add_word(buf_id, word_idx, delta)
        self._record(ShaderIrInst.make(IR_OP_ATOMIC_ADD_U32, result_id=id, result_type=IR_TYPE_U32, a=word_idx, b=delta, const_u32=UInt32(binding)))
        return id

    def bindless_sampled_array_2d(mut self, binding: Int, array_len: Int, set: Int = 0) -> Tuple[UInt32, UInt32]:
        self.ir.graph.bindless_binding = binding
        self.ir.graph.bindless_array_len = array_len
        if self.ir_only:
            return (UInt32(binding + 1), UInt32(array_len))
        return self.mod.bindless_sampled_array_2d(binding, array_len, set)

    def sample_bindless_lod(
        mut self, pair: Tuple[UInt32, UInt32], tex_idx: UInt32, uv: UInt32, lod: UInt32
    ) -> UInt32:
        self.ir.graph.uses_texture = True
        var id = self._alloc_ir_id() if self.ir_only else self.mod.sample_bindless_lod(pair, tex_idx, uv, lod)
        self._record(ShaderIrInst.make(IR_OP_SAMPLE_LOD, result_id=id, result_type=IR_TYPE_VEC4, a=tex_idx, b=uv, c=lod))
        return id

    def sample_bindless_grad(
        mut self, pair: Tuple[UInt32, UInt32], tex_idx: UInt32, uv: UInt32, ddx: UInt32, ddy: UInt32
    ) -> UInt32:
        self.ir.graph.uses_texture = True
        self.ir.graph.uses_sample_grad = True
        var id = self._alloc_ir_id() if self.ir_only else self.mod.sample_bindless_grad(pair, tex_idx, uv, ddx, ddy)
        self._record(ShaderIrInst.make(IR_OP_SAMPLE_GRAD, result_id=id, result_type=IR_TYPE_VEC4, a=tex_idx, b=uv, c=ddx, d=ddy))
        return id

    def sampled_image_2d(mut self, binding: Int, set: Int = 0, is_uint: Bool = False, is_cube: Bool = False) -> Tuple[UInt32, UInt32]:
        if self.ir_only:
            return (UInt32(binding), UInt32(binding))
        return self.mod.sampled_image_2d(binding, set, is_uint=is_uint, is_cube=is_cube)

    def sample_2d_lod(mut self, pair: Tuple[UInt32, UInt32], uv: UInt32, lod: UInt32) -> UInt32:
        self.ir.graph.uses_texture = True
        var id = self._alloc_ir_id() if self.ir_only else self.mod.sample_2d_lod(pair, uv, lod)
        self._record(ShaderIrInst.make(IR_OP_SAMPLE_2D, result_id=id, result_type=IR_TYPE_VEC4, a=uv, b=lod, const_u32=pair[0]))
        return id

    def texel_fetch_f2d(mut self, pair: Tuple[UInt32, UInt32], coord: UInt32, lod: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.texel_fetch_f2d(pair, coord, lod)
        self._record(ShaderIrInst.make(IR_OP_IMAGE_LOAD_RGBA, result_id=id, result_type=IR_TYPE_VEC4, a=coord, b=lod, const_u32=pair[0]))
        return id

    def sample_cube_lod(mut self, pair: Tuple[UInt32, UInt32], dir_v: UInt32, lod: UInt32) -> UInt32:
        self.ir.graph.uses_texture = True
        var id = self._alloc_ir_id() if self.ir_only else self.mod.sample_cube_lod(pair, dir_v, lod)
        self._record(ShaderIrInst.make(IR_OP_SAMPLE_2D, result_id=id, result_type=IR_TYPE_VEC4, a=dir_v, b=lod, const_u32=pair[0]))
        return id

    def workgroup_array_f32(mut self, size: Int) -> Tuple[UInt32, UInt32]:
        var lid = self.ir.add_lds_array("lds_f32_" + String(len(self.ir.graph.lds_arrays)), IR_TYPE_F32, size)
        if self.ir_only:
            self.lds_var_to_id[Int(lid)] = lid
            return (lid, lid)
        var pair = self.mod.workgroup_array_f32(size)
        self.lds_var_to_id[Int(pair[1])] = lid
        return pair

    def workgroup_array_u32(mut self, size: Int) -> Tuple[UInt32, UInt32]:
        var lid = self.ir.add_lds_array("lds_u32_" + String(len(self.ir.graph.lds_arrays)), IR_TYPE_U32, size)
        if self.ir_only:
            self.lds_var_to_id[Int(lid)] = lid
            return (lid, lid)
        var pair = self.mod.workgroup_array_u32(size)
        self.lds_var_to_id[Int(pair[1])] = lid
        return pair

    def load_workgroup_f32(mut self, ptr_t: UInt32, var_id: UInt32, idx: UInt32) -> UInt32:
        var lid = self.lds_var_to_id.get(Int(var_id)).or_else(var_id)
        var id = self._alloc_ir_id() if self.ir_only else self.mod.load_workgroup_f32(ptr_t, var_id, idx)
        self._record(ShaderIrInst.make(IR_OP_LDS_LOAD_F32, result_id=id, result_type=IR_TYPE_F32, a=idx, const_u32=lid))
        return id

    def load_workgroup_u32(mut self, ptr_t: UInt32, var_id: UInt32, idx: UInt32) -> UInt32:
        var lid = self.lds_var_to_id.get(Int(var_id)).or_else(var_id)
        var id = self._alloc_ir_id() if self.ir_only else self.mod.load_workgroup_u32(ptr_t, var_id, idx)
        self._record(ShaderIrInst.make(IR_OP_LDS_LOAD_U32, result_id=id, result_type=IR_TYPE_U32, a=idx, const_u32=lid))
        return id

    def store_workgroup_f32(mut self, ptr_t: UInt32, var_id: UInt32, idx: UInt32, val: UInt32):
        var lid = self.lds_var_to_id.get(Int(var_id)).or_else(var_id)
        if not self.ir_only:
            self.mod.store_workgroup_f32(ptr_t, var_id, idx, val)
        self._record(ShaderIrInst.make(IR_OP_LDS_STORE_F32, a=idx, b=val, const_u32=lid))

    def store_workgroup_u32(mut self, ptr_t: UInt32, var_id: UInt32, idx: UInt32, val: UInt32):
        var lid = self.lds_var_to_id.get(Int(var_id)).or_else(var_id)
        if not self.ir_only:
            self.mod.store_workgroup_u32(ptr_t, var_id, idx, val)
        self._record(ShaderIrInst.make(IR_OP_LDS_STORE_U32, a=idx, b=val, const_u32=lid))

    def atomic_add_workgroup_u32(mut self, ptr_t: UInt32, var_id: UInt32, idx: UInt32, val: UInt32) -> UInt32:
        var lid = self.lds_var_to_id.get(Int(var_id)).or_else(var_id)
        var id = self._alloc_ir_id() if self.ir_only else self.mod.atomic_add_workgroup_u32(ptr_t, var_id, idx, val)
        self._record(ShaderIrInst.make(IR_OP_ATOMIC_ADD_U32, result_id=id, result_type=IR_TYPE_U32, a=idx, b=val, const_u32=lid))
        return id

    def storage_image_2d(mut self, binding: Int, set: Int = 0, format: UInt32 = IMAGE_FORMAT_RGBA16F) -> Tuple[UInt32, UInt32]:
        _ = self.ir.declare_image(binding, "img_" + String(binding), format, False)
        if self.ir_only:
            self.img_var_to_binding[binding] = binding
            return (UInt32(binding), UInt32(binding))
        var pair = self.mod.storage_image_2d(binding, set, format)
        self.img_var_to_binding[Int(pair[1])] = binding
        return pair

    def image_read(mut self, pair: Tuple[UInt32, UInt32], ucoord: UInt32) -> UInt32:
        var binding = self.img_var_to_binding.get(Int(pair[1])).or_else(Int(pair[1]))
        var id = self._alloc_ir_id() if self.ir_only else self.mod.image_read(pair, ucoord)
        self._record(ShaderIrInst.make(IR_OP_IMAGE_LOAD_RGBA, result_id=id, result_type=IR_TYPE_VEC4, a=ucoord, const_u32=UInt32(binding)))
        return id

    def image_write(mut self, pair: Tuple[UInt32, UInt32], ucoord: UInt32, rgba: UInt32):
        var binding = self.img_var_to_binding.get(Int(pair[1])).or_else(Int(pair[1]))
        if not self.ir_only:
            self.mod.image_write(pair, ucoord, rgba)
        self._record(ShaderIrInst.make(IR_OP_IMAGE_STORE_RGBA, a=ucoord, b=rgba, const_u32=UInt32(binding)))

    def invocation_axis(mut self, axis: Int) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.invocation_axis(axis)
        var op = IR_OP_GLOBAL_ID_X if axis == 0 else (IR_OP_GLOBAL_ID_Y if axis == 1 else IR_OP_GLOBAL_ID_Z)
        self._record(ShaderIrInst.make(op, result_id=id, result_type=IR_TYPE_U32))
        return id

    def push_word(mut self, index: Int) -> UInt32:
        if index + 1 > self.ir.graph.push_word_count:
            self.ir.graph.push_word_count = index + 1
        var id = self._alloc_ir_id() if self.ir_only else self.mod.push_word(index)
        self._record(ShaderIrInst.make(IR_OP_PUSH_U32, result_id=id, result_type=IR_TYPE_U32, const_u32=UInt32(index)))
        return id

    def push_float(mut self, index: Int) -> UInt32:
        if index + 1 > self.ir.graph.push_word_count:
            self.ir.graph.push_word_count = index + 1
        var id = self._alloc_ir_id() if self.ir_only else self.mod.push_float(index)
        self._record(ShaderIrInst.make(IR_OP_PUSH_F32, result_id=id, result_type=IR_TYPE_F32, const_u32=UInt32(index)))
        return id

    def begin_if(mut self, cond: UInt32):
        if not self.ir_only:
            self.mod.begin_if(cond)
        self._record(ShaderIrInst.make(IR_OP_IF_BEGIN, a=cond))

    def begin_else(mut self):
        if not self.ir_only:
            self.mod.begin_else()
        self._record(ShaderIrInst.make(IR_OP_ELSE))

    def end_if(mut self):
        if not self.ir_only:
            self.mod.end_if()
        self._record(ShaderIrInst.make(IR_OP_IF_END))

    def begin_loop(mut self):
        if not self.ir_only:
            self.mod.begin_loop()
        self._record(ShaderIrInst.make(IR_OP_LOOP_BEGIN))

    def break_if(mut self, cond: UInt32):
        if not self.ir_only:
            self.mod.break_if(cond)
        self._record(ShaderIrInst.make(IR_OP_BREAK_IF, a=cond))

    def continue_if(mut self, cond: UInt32):
        if not self.ir_only:
            self.mod.continue_if(cond)
        self._record(ShaderIrInst.make(IR_OP_CONTINUE_IF, a=cond))

    def end_loop(mut self):
        if not self.ir_only:
            self.mod.end_loop()
        self._record(ShaderIrInst.make(IR_OP_LOOP_END))

    def return_if(mut self, cond: UInt32):
        if not self.ir_only:
            self.mod.return_if(cond)
        self._record(ShaderIrInst.make(IR_OP_RETURN_IF, a=cond))

    def workgroup_barrier(mut self):
        if not self.ir_only:
            self.mod.workgroup_barrier()
        self._record(ShaderIrInst.make(IR_OP_WORKGROUP_BARRIER))

    def memory_barrier(mut self, mem_scope: UInt32, mem_semantics: UInt32):
        if not self.ir_only:
            self.mod.memory_barrier(mem_scope, mem_semantics)
        self._record(
            ShaderIrInst.make(
                IR_OP_MEMORY_BARRIER,
                const_u32=mem_semantics,
                const_f32=Float32(mem_scope),
            )
        )

    def subgroup_elect(mut self) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.subgroup_elect()
        self._record(ShaderIrInst.make(IR_OP_SUBGROUP_ELECT, result_id=id, result_type=IR_TYPE_BOOL))
        return id

    def subgroup_ballot_x(mut self, pred: UInt32) -> UInt32:
        var id: UInt32
        if self.ir_only:
            id = self._alloc_ir_id()
        else:
            var b4 = self.mod.subgroup_ballot(pred)
            id = self.mod.extract_u(b4, 0)
        self._record(ShaderIrInst.make(IR_OP_SUBGROUP_BALLOT, result_id=id, result_type=IR_TYPE_U32, a=pred))
        return id

    def subgroup_fadd(mut self, val: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.subgroup_fadd(val)
        self._record(ShaderIrInst.make(IR_OP_SUBGROUP_ADD_F32, result_id=id, result_type=IR_TYPE_F32, a=val))
        return id

    def subgroup_iadd(mut self, val: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.subgroup_iadd(val)
        self._record(ShaderIrInst.make(IR_OP_SUBGROUP_ADD_U32, result_id=id, result_type=IR_TYPE_U32, a=val))
        return id

    def ray_query_hit_t(
        mut self,
        origin_v3: UInt32,
        dir_v3: UInt32,
        t_min: UInt32,
        t_max: UInt32,
        tlas_binding: Int = 25,
    ) -> UInt32:
        self.ir.graph.is_portable = False
        self.ir.graph.non_portable_reason = String("ray_query")
        var id: UInt32
        if self.ir_only:
            id = self._alloc_ir_id()
        elif self.mod.type_ray_query_khr != 0:
            var tlas_v = self.mod.acceleration_structure(tlas_binding)
            var rq = self.mod.ray_query_var()
            self.mod.ray_query_init(
                rq, tlas_v, self.mod.uint(1), self.mod.uint(0xFF), origin_v3, t_min, dir_v3, t_max
            )
            self.mod.begin_loop()
            self.mod.break_if(self.mod.logical_not(self.mod.ray_query_proceed(rq)))
            self.mod.end_loop()
            var hit = self.mod.ine(self.mod.ray_query_committed_type(rq), self.mod.uint(0))
            id = self.mod.select_f(hit, self.mod.ray_query_committed_t(rq), self.mod.float(-1.0))
        else:
            id = self.mod.float(-1.0)
        self._record(
            ShaderIrInst.make(
                IR_OP_RAY_QUERY,
                result_id=id,
                result_type=IR_TYPE_F32,
                a=origin_v3,
                b=dir_v3,
                c=t_min,
                d=t_max,
                const_u32=UInt32(tlas_binding),
                label="hit_t",
            )
        )
        return id

    def ray_query_occluded(
        mut self,
        origin_v3: UInt32,
        dir_v3: UInt32,
        t_min: UInt32,
        t_max: UInt32,
        tlas_binding: Int = 25,
    ) -> UInt32:
        self.ir.graph.is_portable = False
        self.ir.graph.non_portable_reason = String("ray_query")
        var id: UInt32
        if self.ir_only:
            id = self._alloc_ir_id()
        elif self.mod.type_ray_query_khr != 0:
            var tlas_v = self.mod.acceleration_structure(tlas_binding)
            var rq = self.mod.ray_query_var()
            # RAY_FLAG_OPAQUE_KHR | RAY_FLAG_TERMINATE_ON_FIRST_HIT_KHR = 1 | 4 = 5
            self.mod.ray_query_init(
                rq, tlas_v, self.mod.uint(5), self.mod.uint(0xFF), origin_v3, t_min, dir_v3, t_max
            )
            self.mod.begin_loop()
            self.mod.break_if(self.mod.logical_not(self.mod.ray_query_proceed(rq)))
            self.mod.end_loop()
            id = self.mod.ine(self.mod.ray_query_committed_type(rq), self.mod.uint(0))
        else:
            id = self.mod.ieq(self.mod.uint(1), self.mod.uint(0))
        self._record(
            ShaderIrInst.make(
                IR_OP_RAY_QUERY,
                result_id=id,
                result_type=IR_TYPE_BOOL,
                a=origin_v3,
                b=dir_v3,
                c=t_min,
                d=t_max,
                const_u32=UInt32(tlas_binding),
                label="occluded",
            )
        )
        return id

    def spec_constant_bool(mut self, spec_id: Int, default_val: Bool) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.spec_constant_bool(spec_id, default_val)
        self.ir_header.append(
            ShaderIrInst.make(
                IR_OP_SPEC_CONST_BOOL,
                result_id=id,
                result_type=IR_TYPE_BOOL,
                const_u32=UInt32(1) if default_val else UInt32(0),
                const_f32=Float32(spec_id),
            )
        )
        return id

    def spec_constant_u32(mut self, spec_id: Int, default_val: UInt32) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.spec_constant_u32(spec_id, default_val)
        self.ir_header.append(
            ShaderIrInst.make(
                IR_OP_SPEC_CONST_U32,
                result_id=id,
                result_type=IR_TYPE_U32,
                const_u32=default_val,
                const_f32=Float32(spec_id),
            )
        )
        return id

    def fresh_ir_input(mut self, name: String, type_kind: Int, param_slot: Int) -> UInt32:
        var id = self._alloc_ir_id() if self.ir_only else self.mod.fresh()
        if param_slot >= 0:
            self.ir_header.append(
                ShaderIrInst.make(
                    IR_OP_PARAM_F32,
                    result_id=id,
                    result_type=IR_TYPE_F32,
                    const_u32=UInt32(param_slot),
                    label=name,
                )
            )
        else:
            self.ir_header.append(
                ShaderIrInst.make(
                    IR_OP_INPUT,
                    result_id=id,
                    result_type=type_kind,
                    label=name,
                )
            )
        return id

    def build_direct_ir(
        self,
        name: String,
        ir_inputs: List[ShaderIrInput],
        ir_outputs: List[ShaderIrOutput],
        params: ShaderParamBlock,
    ) -> ShaderIrGraph:
        var g = self.ir.graph.copy()
        g.name = name
        g.direct_authored = True
        g.params = params.copy()
        g.inputs = List[ShaderIrInput](capacity=len(ir_inputs))
        for i in range(len(ir_inputs)):
            g.inputs.append(ir_inputs[i].copy())
        g.outputs = List[ShaderIrOutput](capacity=len(ir_outputs))
        for i in range(len(ir_outputs)):
            g.outputs.append(ir_outputs[i].copy())
        # Prepend dominating header declarations (inputs/params/vars/spec-consts) & scalar constants
        var merged = List[ShaderIrInst](capacity=len(self.ir_header) + len(self.ir_consts) + len(self.ir.graph.insts))
        for i in range(len(self.ir_header)):
            merged.append(self.ir_header[i].copy())
        for i in range(len(self.ir_consts)):
            merged.append(self.ir_consts[i].copy())
        for i in range(len(self.ir.graph.insts)):
            merged.append(self.ir.graph.insts[i].copy())
        g.insts = merged^
        g.rebuild_blocks()
        return g^


@always_inline
def _mod(addr: Int) -> Pointer[_ShaderDslHost, MutAnyOrigin]:
    return Pointer[_ShaderDslHost, MutAnyOrigin](unsafe_from_address=addr)


# ============================================================================
# 1. Core Scalar Types (`GpuBool`, `GpuU32`, `GpuF32`)
# ============================================================================

@fieldwise_init
struct GpuBool(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var id: UInt32

    @always_inline
    def __and__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].logical_and(self.id, rhs.id))

    @always_inline
    def __or__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].logical_or(self.id, rhs.id))

    @always_inline
    def __invert__(self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].logical_not(self.id))

    @always_inline
    def not_(self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].logical_not(self.id))


@fieldwise_init
struct GpuU32(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var id: UInt32

    @always_inline
    def __add__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].iadd(self.id, rhs.id))

    @always_inline
    def __add__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].iadd(self.id, m[].uint(rhs)))

    @always_inline
    def __radd__(self, lhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].iadd(m[].uint(lhs), self.id))

    @always_inline
    def __sub__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].isub(self.id, rhs.id))

    @always_inline
    def __sub__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].isub(self.id, m[].uint(rhs)))

    @always_inline
    def __rsub__(self, lhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].isub(m[].uint(lhs), self.id))

    @always_inline
    def __mul__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].imul(self.id, rhs.id))

    @always_inline
    def __mul__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].imul(self.id, m[].uint(rhs)))

    @always_inline
    def __rmul__(self, lhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].imul(m[].uint(lhs), self.id))

    @always_inline
    def __floordiv__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].udiv(self.id, rhs.id))

    @always_inline
    def __floordiv__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].udiv(self.id, m[].uint(rhs)))

    @always_inline
    def __mod__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].umod(self.id, rhs.id))

    @always_inline
    def __mod__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].umod(self.id, m[].uint(rhs)))

    @always_inline
    def __and__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].bit_and(self.id, rhs.id))

    @always_inline
    def __and__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].bit_and(self.id, m[].uint(rhs)))

    @always_inline
    def __or__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].bit_or(self.id, rhs.id))

    @always_inline
    def __or__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].bit_or(self.id, m[].uint(rhs)))

    @always_inline
    def __xor__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].bit_xor(self.id, rhs.id))

    @always_inline
    def __xor__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].bit_xor(self.id, m[].uint(rhs)))

    @always_inline
    def __lshift__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].shl(self.id, rhs.id))

    @always_inline
    def __lshift__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].shl(self.id, m[].uint(rhs)))

    @always_inline
    def __rshift__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].shr(self.id, rhs.id))

    @always_inline
    def __rshift__(self, rhs: UInt32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].shr(self.id, m[].uint(rhs)))

    @always_inline
    def eq(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].ieq(self.id, rhs.id))

    @always_inline
    def eq(self, rhs: UInt32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].ieq(self.id, m[].uint(rhs)))

    @always_inline
    def ne(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].ine(self.id, rhs.id))

    @always_inline
    def ne(self, rhs: UInt32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].ine(self.id, m[].uint(rhs)))

    @always_inline
    def lt(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].ult(self.id, rhs.id))

    @always_inline
    def lt(self, rhs: UInt32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].ult(self.id, m[].uint(rhs)))

    @always_inline
    def ge(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].uge(self.id, rhs.id))

    @always_inline
    def ge(self, rhs: UInt32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].uge(self.id, m[].uint(rhs)))

    @always_inline
    def to_f32(self) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].float_from_uint(self.id))

    @always_inline
    def bitcast_f32(self) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].bitcast_float(self.id))


@fieldwise_init
struct GpuF32(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var id: UInt32

    @always_inline
    def __neg__(self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].fneg(self.id))

    @always_inline
    def __add__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].fadd(self.id, rhs.id))

    @always_inline
    def __add__(self, rhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fadd(self.id, m[].float(rhs)))

    @always_inline
    def __radd__(self, lhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fadd(m[].float(lhs), self.id))

    @always_inline
    def __sub__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].fsub(self.id, rhs.id))

    @always_inline
    def __sub__(self, rhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fsub(self.id, m[].float(rhs)))

    @always_inline
    def __rsub__(self, lhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fsub(m[].float(lhs), self.id))

    @always_inline
    def __mul__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].fmul(self.id, rhs.id))

    @always_inline
    def __mul__(self, rhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fmul(self.id, m[].float(rhs)))

    @always_inline
    def __rmul__(self, lhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fmul(m[].float(lhs), self.id))

    @always_inline
    def __truediv__(self, rhs: Self) -> Self:
        return Self(self.mod_addr, _mod(self.mod_addr)[].fdiv(self.id, rhs.id))

    @always_inline
    def __truediv__(self, rhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fdiv(self.id, m[].float(rhs)))

    @always_inline
    def __rtruediv__(self, lhs: Float32) -> Self:
        var m = _mod(self.mod_addr)
        return Self(self.mod_addr, m[].fdiv(m[].float(lhs), self.id))

    @always_inline
    def lt(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].flt(self.id, rhs.id))

    @always_inline
    def lt(self, rhs: Float32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].flt(self.id, m[].float(rhs)))

    @always_inline
    def gt(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].fgt(self.id, rhs.id))

    @always_inline
    def gt(self, rhs: Float32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].fgt(self.id, m[].float(rhs)))

    @always_inline
    def ge(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].fge(self.id, rhs.id))

    @always_inline
    def ge(self, rhs: Float32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].fge(self.id, m[].float(rhs)))

    @always_inline
    def le(self, rhs: Self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].fle(self.id, rhs.id))

    @always_inline
    def le(self, rhs: Float32) -> GpuBool:
        var m = _mod(self.mod_addr)
        return GpuBool(self.mod_addr, m[].fle(self.id, m[].float(rhs)))

    @always_inline
    def saturate_u32(self) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].saturate_uint(self.id))

    @always_inline
    def bitcast_u32(self) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].bitcast_uint(self.id))


# ============================================================================
# 2. Vector & Matrix Types (`GpuVec2`, `GpuVec3`, `GpuVec4`, `GpuMat4`)
# ============================================================================

@fieldwise_init
struct GpuVec2(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var x_id: UInt32
    var y_id: UInt32

    def __init__(out self, x: GpuF32, y: GpuF32):
        self.mod_addr = x.mod_addr
        self.x_id = x.id
        self.y_id = y.id

    @always_inline
    def x(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.x_id)

    @always_inline
    def y(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.y_id)

    @always_inline
    def __add__(self, rhs: Self) -> Self:
        return Self(self.x() + rhs.x(), self.y() + rhs.y())

    @always_inline
    def __sub__(self, rhs: Self) -> Self:
        return Self(self.x() - rhs.x(), self.y() - rhs.y())

    @always_inline
    def __mul__(self, rhs: Self) -> Self:
        return Self(self.x() * rhs.x(), self.y() * rhs.y())

    @always_inline
    def __mul__(self, s: GpuF32) -> Self:
        return Self(self.x() * s, self.y() * s)

    @always_inline
    def __mul__(self, s: Float32) -> Self:
        return Self(self.x() * s, self.y() * s)

    @always_inline
    def __rmul__(self, s: GpuF32) -> Self:
        return Self(self.x() * s, self.y() * s)

    @always_inline
    def __rmul__(self, s: Float32) -> Self:
        return Self(self.x() * s, self.y() * s)

    @always_inline
    def dot(self, rhs: Self) -> GpuF32:
        var m = _mod(self.mod_addr)
        return GpuF32(self.mod_addr, m[].fma(self.x_id, rhs.x_id, m[].fmul(self.y_id, rhs.y_id)))

    @always_inline
    def length_squared(self) -> GpuF32:
        return self.dot(self)

    @always_inline
    def length(self) -> GpuF32:
        var m = _mod(self.mod_addr)
        return GpuF32(self.mod_addr, m[].fsqrt(m[].nmax(m[].float(0.0), self.dot(self).id)))

    @always_inline
    def to_spv(self) -> UInt32:
        return _mod(self.mod_addr)[].vec2(self.x_id, self.y_id)

    @staticmethod
    def from_spv(mod_addr: Int, v_id: UInt32) -> Self:
        var m = _mod(mod_addr)
        return Self(mod_addr, m[].extract_f(v_id, 0), m[].extract_f(v_id, 1))


@fieldwise_init
struct GpuVec3(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var x_id: UInt32
    var y_id: UInt32
    var z_id: UInt32

    def __init__(out self, x: GpuF32, y: GpuF32, z: GpuF32):
        self.mod_addr = x.mod_addr
        self.x_id = x.id
        self.y_id = y.id
        self.z_id = z.id

    @always_inline
    def x(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.x_id)

    @always_inline
    def y(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.y_id)

    @always_inline
    def z(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.z_id)

    @always_inline
    def __neg__(self) -> Self:
        return Self(-self.x(), -self.y(), -self.z())

    @always_inline
    def __add__(self, rhs: Self) -> Self:
        return Self(self.x() + rhs.x(), self.y() + rhs.y(), self.z() + rhs.z())

    @always_inline
    def __sub__(self, rhs: Self) -> Self:
        return Self(self.x() - rhs.x(), self.y() - rhs.y(), self.z() - rhs.z())

    @always_inline
    def __mul__(self, rhs: Self) -> Self:
        return Self(self.x() * rhs.x(), self.y() * rhs.y(), self.z() * rhs.z())

    @always_inline
    def __mul__(self, s: GpuF32) -> Self:
        return Self(self.x() * s, self.y() * s, self.z() * s)

    @always_inline
    def __rmul__(self, s: GpuF32) -> Self:
        return Self(self.x() * s, self.y() * s, self.z() * s)

    @always_inline
    def __mul__(self, s: Float32) -> Self:
        return Self(self.x() * s, self.y() * s, self.z() * s)

    @always_inline
    def __rmul__(self, s: Float32) -> Self:
        return Self(self.x() * s, self.y() * s, self.z() * s)

    @always_inline
    def __truediv__(self, s: GpuF32) -> Self:
        var inv = Float32(1.0) / s
        return self * inv

    @always_inline
    def __truediv__(self, s: Float32) -> Self:
        var inv = Float32(1.0) / s
        return self * inv

    @always_inline
    def dot(self, rhs: Self) -> GpuF32:
        var m = _mod(self.mod_addr)
        return GpuF32(
            self.mod_addr,
            m[].fma(self.x_id, rhs.x_id, m[].fma(self.y_id, rhs.y_id, m[].fmul(self.z_id, rhs.z_id))),
        )

    @always_inline
    def cross(self, rhs: Self) -> Self:
        var m = _mod(self.mod_addr)
        var cx = m[].fsub(m[].fmul(self.y_id, rhs.z_id), m[].fmul(self.z_id, rhs.y_id))
        var cy = m[].fsub(m[].fmul(self.z_id, rhs.x_id), m[].fmul(self.x_id, rhs.z_id))
        var cz = m[].fsub(m[].fmul(self.x_id, rhs.y_id), m[].fmul(self.y_id, rhs.x_id))
        return Self(self.mod_addr, cx, cy, cz)

    @always_inline
    def length_squared(self) -> GpuF32:
        return self.dot(self)

    @always_inline
    def length(self) -> GpuF32:
        var m = _mod(self.mod_addr)
        return GpuF32(self.mod_addr, m[].fsqrt(m[].nmax(m[].float(1e-12), self.dot(self).id)))

    @always_inline
    def normalized(self) -> Self:
        var m = _mod(self.mod_addr)
        var len2 = m[].nmax(m[].float(1e-12), self.dot(self).id)
        var inv_l = GpuF32(self.mod_addr, m[].inverse_sqrt(len2))
        return self * inv_l

    @always_inline
    def to_spv(self) -> UInt32:
        return _mod(self.mod_addr)[].vec3(self.x_id, self.y_id, self.z_id)

    @staticmethod
    def from_spv(mod_addr: Int, v_id: UInt32) -> Self:
        var m = _mod(mod_addr)
        return Self(mod_addr, m[].extract_f(v_id, 0), m[].extract_f(v_id, 1), m[].extract_f(v_id, 2))


@fieldwise_init
struct GpuVec4(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var x_id: UInt32
    var y_id: UInt32
    var z_id: UInt32
    var w_id: UInt32

    def __init__(out self, x: GpuF32, y: GpuF32, z: GpuF32, w: GpuF32):
        self.mod_addr = x.mod_addr
        self.x_id = x.id
        self.y_id = y.id
        self.z_id = z.id
        self.w_id = w.id

    def __init__(out self, xyz: GpuVec3, w: GpuF32):
        self.mod_addr = xyz.mod_addr
        self.x_id = xyz.x_id
        self.y_id = xyz.y_id
        self.z_id = xyz.z_id
        self.w_id = w.id

    @always_inline
    def x(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.x_id)

    @always_inline
    def y(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.y_id)

    @always_inline
    def z(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.z_id)

    @always_inline
    def w(self) -> GpuF32:
        return GpuF32(self.mod_addr, self.w_id)

    @always_inline
    def xyz(self) -> GpuVec3:
        return GpuVec3(self.mod_addr, self.x_id, self.y_id, self.z_id)

    @always_inline
    def __add__(self, rhs: Self) -> Self:
        return Self(self.x() + rhs.x(), self.y() + rhs.y(), self.z() + rhs.z(), self.w() + rhs.w())

    @always_inline
    def __sub__(self, rhs: Self) -> Self:
        return Self(self.x() - rhs.x(), self.y() - rhs.y(), self.z() - rhs.z(), self.w() - rhs.w())

    @always_inline
    def __mul__(self, s: GpuF32) -> Self:
        return Self(self.x() * s, self.y() * s, self.z() * s, self.w() * s)

    @always_inline
    def to_spv(self) -> UInt32:
        return _mod(self.mod_addr)[].vec4(self.x_id, self.y_id, self.z_id, self.w_id)

    @staticmethod
    def from_spv(mod_addr: Int, v_id: UInt32) -> Self:
        var m = _mod(mod_addr)
        return Self(
            mod_addr,
            m[].extract_f(v_id, 0),
            m[].extract_f(v_id, 1),
            m[].extract_f(v_id, 2),
            m[].extract_f(v_id, 3),
        )


struct GpuMat4(Copyable, Movable):
    """Column-major 4x4 GPU matrix backed by 16 SSA float IDs."""
    var mod_addr: Int
    var cols: Array[UInt32, 16]

    def __init__(out self, mod_addr: Int):
        self.mod_addr = mod_addr
        self.cols = Array[UInt32, 16](fill=0)

    def mul_point(self, p: GpuVec3) -> GpuVec4:
        var m = _mod(self.mod_addr)
        var rx = m[].fma(self.cols[0], p.x_id, m[].fma(self.cols[4], p.y_id, m[].fma(self.cols[8], p.z_id, self.cols[12])))
        var ry = m[].fma(self.cols[1], p.x_id, m[].fma(self.cols[5], p.y_id, m[].fma(self.cols[9], p.z_id, self.cols[13])))
        var rz = m[].fma(self.cols[2], p.x_id, m[].fma(self.cols[6], p.y_id, m[].fma(self.cols[10], p.z_id, self.cols[14])))
        var rw = m[].fma(self.cols[3], p.x_id, m[].fma(self.cols[7], p.y_id, m[].fma(self.cols[11], p.z_id, self.cols[15])))
        return GpuVec4(self.mod_addr, rx, ry, rz, rw)

    def mul_dir(self, d: GpuVec3) -> GpuVec3:
        var m = _mod(self.mod_addr)
        var rx = m[].fma(self.cols[0], d.x_id, m[].fma(self.cols[4], d.y_id, m[].fmul(self.cols[8], d.z_id)))
        var ry = m[].fma(self.cols[1], d.x_id, m[].fma(self.cols[5], d.y_id, m[].fmul(self.cols[9], d.z_id)))
        var rz = m[].fma(self.cols[2], d.x_id, m[].fma(self.cols[6], d.y_id, m[].fmul(self.cols[10], d.z_id)))
        return GpuVec3(self.mod_addr, rx, ry, rz)


# ============================================================================
# 3. Mutable Function Variables (`GpuVarF32`, `GpuVarU32`, `GpuVarVec3`)
# ============================================================================

@fieldwise_init
struct GpuVarU32(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var var_id: UInt32

    @always_inline
    def get(self) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].load_u(self.var_id))

    @always_inline
    def set(self, val: GpuU32):
        _mod(self.mod_addr)[].store(self.var_id, val.id)


@fieldwise_init
struct GpuVarF32(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var var_id: UInt32

    @always_inline
    def get(self) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].load_f(self.var_id))

    @always_inline
    def set(self, val: GpuF32):
        _mod(self.mod_addr)[].store(self.var_id, val.id)


@fieldwise_init
struct GpuVarVec3(Copyable, ImplicitlyCopyable, Movable):
    var vx: GpuVarF32
    var vy: GpuVarF32
    var vz: GpuVarF32

    @always_inline
    def get(self) -> GpuVec3:
        return GpuVec3(self.vx.get(), self.vy.get(), self.vz.get())

    @always_inline
    def set(self, v: GpuVec3):
        self.vx.set(v.x())
        self.vy.set(v.y())
        self.vz.set(v.z())


# ============================================================================
# 4. Typed Resource Handles (`BufferRef[StrideWords]`, `SampledTex2D`, `BindlessTex2D`)
# ============================================================================

@fieldwise_init
struct BufferRef[StrideWords: Int = 1](Copyable, ImplicitlyCopyable, Movable):
    """Typed storage buffer handle with compile-time element word stride specialization."""
    var mod_addr: Int
    var buf_id: UInt32

    @always_inline
    def base_word(self, elem_idx: GpuU32) -> GpuU32:
        if Self.StrideWords == 1:
            return elem_idx
        return elem_idx * UInt32(Self.StrideWords)

    @always_inline
    def load_u32(self, word_idx: GpuU32) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].load_word(self.buf_id, word_idx.id))

    @always_inline
    def load_f32(self, word_idx: GpuU32) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].load_float(self.buf_id, word_idx.id))

    @always_inline
    def load_field_f32(self, elem_idx: GpuU32, field_word: Int) -> GpuF32:
        var off = self.base_word(elem_idx)
        if field_word == 0:
            return self.load_f32(off)
        return self.load_f32(off + UInt32(field_word))

    @always_inline
    def load_field_u32(self, elem_idx: GpuU32, field_word: Int) -> GpuU32:
        var off = self.base_word(elem_idx)
        if field_word == 0:
            return self.load_u32(off)
        return self.load_u32(off + UInt32(field_word))

    @always_inline
    def load_vec3(self, word_idx: GpuU32) -> GpuVec3:
        return GpuVec3(
            self.load_f32(word_idx),
            self.load_f32(word_idx + UInt32(1)),
            self.load_f32(word_idx + UInt32(2)),
        )

    @always_inline
    def load_vec4(self, word_idx: GpuU32) -> GpuVec4:
        return GpuVec4(
            self.load_f32(word_idx),
            self.load_f32(word_idx + UInt32(1)),
            self.load_f32(word_idx + UInt32(2)),
            self.load_f32(word_idx + UInt32(3)),
        )

    def load_mat4(self, word_idx: GpuU32) -> GpuMat4:
        var mat = GpuMat4(self.mod_addr)
        mat.cols[0] = self.load_f32(word_idx).id
        for k in range(1, 16):
            mat.cols[k] = self.load_f32(word_idx + UInt32(k)).id
        return mat^

    @always_inline
    def store_u32(self, word_idx: GpuU32, val: GpuU32):
        _mod(self.mod_addr)[].store_word(self.buf_id, word_idx.id, val.id)

    @always_inline
    def store_f32(self, word_idx: GpuU32, val: GpuF32):
        _mod(self.mod_addr)[].store_float(self.buf_id, word_idx.id, val.id)

    @always_inline
    def store_vec3(self, word_idx: GpuU32, v: GpuVec3):
        self.store_f32(word_idx, v.x())
        self.store_f32(word_idx + UInt32(1), v.y())
        self.store_f32(word_idx + UInt32(2), v.z())

    @always_inline
    def store_vec4(self, word_idx: GpuU32, v: GpuVec4):
        self.store_f32(word_idx, v.x())
        self.store_f32(word_idx + UInt32(1), v.y())
        self.store_f32(word_idx + UInt32(2), v.z())
        self.store_f32(word_idx + UInt32(3), v.w())

    @always_inline
    def atomic_add(self, word_idx: GpuU32, delta: GpuU32) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].atomic_add_word(self.buf_id, word_idx.id, delta.id))


@fieldwise_init
struct SampledTex2D(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var samp_type: UInt32
    var var_id: UInt32

    @always_inline
    def sample_lod(self, uv: GpuVec2, lod: GpuF32) -> GpuVec4:
        var v4 = _mod(self.mod_addr)[].sample_2d_lod((self.samp_type, self.var_id), uv.to_spv(), lod.id)
        return GpuVec4.from_spv(self.mod_addr, v4)

    @always_inline
    def fetch_f32(self, x: GpuU32, y: GpuU32, lod: GpuU32) -> GpuVec4:
        var m = _mod(self.mod_addr)
        var v4 = m[].texel_fetch_f2d((self.samp_type, self.var_id), m[].uvec2(x.id, y.id), lod.id)
        return GpuVec4.from_spv(self.mod_addr, v4)


@fieldwise_init
struct SampledCube(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var samp_type: UInt32
    var var_id: UInt32

    @always_inline
    def sample_lod(self, dir_v: GpuVec3, lod: GpuF32) -> GpuVec4:
        var v4 = _mod(self.mod_addr)[].sample_cube_lod((self.samp_type, self.var_id), dir_v.to_spv(), lod.id)
        return GpuVec4.from_spv(self.mod_addr, v4)


@fieldwise_init
struct BindlessTex2D(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var elem_ptr_type: UInt32
    var array_var_id: UInt32

    @always_inline
    def is_valid_slot(self, tex_idx: GpuU32) -> GpuBool:
        """Full 16-bit bindless validity check (`0..BINDLESS_MAX_SLOTS-1`, `0xFFFF` unbound)."""
        return tex_idx.lt(BINDLESS_MAX_SLOTS)

    @always_inline
    def safe_slot(self, tex_idx: GpuU32) -> GpuU32:
        """Clamps unbound 16-bit sentinel slots (`>= BINDLESS_MAX_SLOTS`) to slot `0` before indexing."""
        var m = _mod(self.mod_addr)
        var valid = self.is_valid_slot(tex_idx)
        return GpuU32(self.mod_addr, m[].select_u(valid.id, tex_idx.id, m[].uint(0)))

    @always_inline
    def sample_grad(self, tex_idx: GpuU32, uv: GpuVec2, ddx: GpuVec2, ddy: GpuVec2) -> GpuVec4:
        var v4 = _mod(self.mod_addr)[].sample_bindless_grad(
            (self.elem_ptr_type, self.array_var_id),
            tex_idx.id,
            uv.to_spv(),
            ddx.to_spv(),
            ddy.to_spv(),
        )
        return GpuVec4.from_spv(self.mod_addr, v4)

    @always_inline
    def sample_grad_checked(
        self,
        tex_idx: GpuU32,
        uv: GpuVec2,
        ddx: GpuVec2,
        ddy: GpuVec2,
        fallback: GpuVec4,
    ) -> GpuVec4:
        """16-bit bindless explicit-gradient sample returning `fallback` when `tex_idx` is unbound."""
        var valid = self.is_valid_slot(tex_idx)
        var safe_idx = self.safe_slot(tex_idx)
        var sampled = self.sample_grad(safe_idx, uv, ddx, ddy)
        return select_vec4(valid, sampled, fallback)

    @always_inline
    def sample_lod(self, tex_idx: GpuU32, uv: GpuVec2, lod: GpuF32) -> GpuVec4:
        var v4 = _mod(self.mod_addr)[].sample_bindless_lod(
            (self.elem_ptr_type, self.array_var_id),
            tex_idx.id,
            uv.to_spv(),
            lod.id,
        )
        return GpuVec4.from_spv(self.mod_addr, v4)

    @always_inline
    def sample_lod_checked(
        self,
        tex_idx: GpuU32,
        uv: GpuVec2,
        lod: GpuF32,
        fallback: GpuVec4,
    ) -> GpuVec4:
        """16-bit bindless explicit-LOD sample returning `fallback` when `tex_idx` is unbound."""
        var valid = self.is_valid_slot(tex_idx)
        var safe_idx = self.safe_slot(tex_idx)
        var sampled = self.sample_lod(safe_idx, uv, lod)
        return select_vec4(valid, sampled, fallback)


# ============================================================================
# 4b. Workgroup LDS Arrays & 2D Storage Images
# ============================================================================

@fieldwise_init
struct GpuSharedArrayF32[Size: Int](Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var ptr_elem_t: UInt32
    var var_id: UInt32

    @always_inline
    def load(self, index: GpuU32) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].load_workgroup_f32(self.ptr_elem_t, self.var_id, index.id))

    @always_inline
    def store(self, index: GpuU32, value: GpuF32):
        _mod(self.mod_addr)[].store_workgroup_f32(self.ptr_elem_t, self.var_id, index.id, value.id)


@fieldwise_init
struct GpuSharedArrayU32[Size: Int](Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var ptr_elem_t: UInt32
    var var_id: UInt32

    @always_inline
    def load(self, index: GpuU32) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].load_workgroup_u32(self.ptr_elem_t, self.var_id, index.id))

    @always_inline
    def store(self, index: GpuU32, value: GpuU32):
        _mod(self.mod_addr)[].store_workgroup_u32(self.ptr_elem_t, self.var_id, index.id, value.id)

    @always_inline
    def atomic_add(self, index: GpuU32, value: GpuU32) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].atomic_add_workgroup_u32(self.ptr_elem_t, self.var_id, index.id, value.id))


@fieldwise_init
struct StorageImage2D(Copyable, ImplicitlyCopyable, Movable):
    var mod_addr: Int
    var image_type: UInt32
    var var_id: UInt32

    @always_inline
    def read(self, coord: GpuVec2) -> GpuVec4:
        var m = _mod(self.mod_addr)
        var ucoord = m[].uvec2(m[].uint_from_float(coord.x().id), m[].uint_from_float(coord.y().id))
        var res = m[].image_read((self.image_type, self.var_id), ucoord)
        return GpuVec4.from_spv(self.mod_addr, res)

    @always_inline
    def read_u(self, coord_x: GpuU32, coord_y: GpuU32) -> GpuVec4:
        var m = _mod(self.mod_addr)
        var ucoord = m[].uvec2(coord_x.id, coord_y.id)
        var res = m[].image_read((self.image_type, self.var_id), ucoord)
        return GpuVec4.from_spv(self.mod_addr, res)

    @always_inline
    def write(self, coord: GpuVec2, color: GpuVec4):
        var m = _mod(self.mod_addr)
        var ucoord = m[].uvec2(m[].uint_from_float(coord.x().id), m[].uint_from_float(coord.y().id))
        m[].image_write((self.image_type, self.var_id), ucoord, color.to_spv())

    @always_inline
    def write_u(self, coord_x: GpuU32, coord_y: GpuU32, color: GpuVec4):
        var m = _mod(self.mod_addr)
        var ucoord = m[].uvec2(coord_x.id, coord_y.id)
        m[].image_write((self.image_type, self.var_id), ucoord, color.to_spv())


# ============================================================================
# 5. Intrinsic Math & Selection Functions (Slang / HLSL Style)
# ============================================================================

@always_inline
def dot(a: GpuVec3, b: GpuVec3) -> GpuF32:
    return a.dot(b)


@always_inline
def dot2(a: GpuVec2, b: GpuVec2) -> GpuF32:
    return a.dot(b)


@always_inline
def cross(a: GpuVec3, b: GpuVec3) -> GpuVec3:
    return a.cross(b)


@always_inline
def normalize(v: GpuVec3) -> GpuVec3:
    return v.normalized()


@always_inline
def length(v: GpuVec3) -> GpuF32:
    return v.length()


@always_inline
def length(v: GpuVec2) -> GpuF32:
    return v.length()


@always_inline
def fma_f(a: GpuF32, b: GpuF32, c: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fma(a.id, b.id, c.id))


@always_inline
def abs_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fabs(a.id))


@always_inline
def sqrt_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fsqrt(a.id))


@always_inline
def rsqrt_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].inverse_sqrt(a.id))


@always_inline
def sin_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fsin(a.id))


@always_inline
def cos_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fcos(a.id))


@always_inline
def atan2_f(y: GpuF32, x: GpuF32) -> GpuF32:
    return GpuF32(y.mod_addr, _mod(y.mod_addr)[].fatan2(y.id, x.id))


@always_inline
def exp2_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].exp2(a.id))


@always_inline
def log2_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].log2(a.id))


@always_inline
def pow_f(a: GpuF32, b: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fpow(a.id, b.id))


@always_inline
def pow_f(a: GpuF32, b: Float32) -> GpuF32:
    var m = _mod(a.mod_addr)
    return GpuF32(a.mod_addr, m[].fpow(a.id, m[].float(b)))


@always_inline
def floor_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].ffloor(a.id))


@always_inline
def fract_f(a: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].fract(a.id))


@always_inline
def pack_f16x2(x: GpuF32, y: GpuF32) -> GpuU32:
    """Packs two `f32` scalars into a `u32` via `IR_OP_PACK_F16X2` (`GLSL.std.450 PackHalf2x16`)."""
    return GpuU32(x.mod_addr, _mod(x.mod_addr)[].pack_f16x2(x.id, y.id))


@always_inline
def unpack_f16x2(packed: GpuU32) -> Tuple[GpuF32, GpuF32]:
    """Unpacks a `u32` into two `f32` scalars via `IR_OP_UNPACK_F16X2` (`GLSL.std.450 UnpackHalf2x16`)."""
    var pair = _mod(packed.mod_addr)[].unpack_f16x2(packed.id)
    return (GpuF32(packed.mod_addr, pair[0]), GpuF32(packed.mod_addr, pair[1]))


@always_inline
def min_f(a: GpuF32, b: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].nmin(a.id, b.id))


@always_inline
def min_f(a: GpuF32, b: Float32) -> GpuF32:
    var m = _mod(a.mod_addr)
    return GpuF32(a.mod_addr, m[].nmin(a.id, m[].float(b)))


@always_inline
def max_f(a: GpuF32, b: GpuF32) -> GpuF32:
    return GpuF32(a.mod_addr, _mod(a.mod_addr)[].nmax(a.id, b.id))


@always_inline
def max_f(a: GpuF32, b: Float32) -> GpuF32:
    var m = _mod(a.mod_addr)
    return GpuF32(a.mod_addr, m[].nmax(a.id, m[].float(b)))


@always_inline
def clamp_f(x: GpuF32, lo: GpuF32, hi: GpuF32) -> GpuF32:
    return GpuF32(x.mod_addr, _mod(x.mod_addr)[].nclamp(x.id, lo.id, hi.id))


@always_inline
def clamp_f(x: GpuF32, lo: Float32, hi: Float32) -> GpuF32:
    var m = _mod(x.mod_addr)
    return GpuF32(x.mod_addr, m[].nclamp(x.id, m[].float(lo), m[].float(hi)))


@always_inline
def saturate(x: GpuF32) -> GpuF32:
    return clamp_f(x, Float32(0.0), Float32(1.0))


@always_inline
def min_u(a: GpuU32, b: GpuU32) -> GpuU32:
    return GpuU32(a.mod_addr, _mod(a.mod_addr)[].umin(a.id, b.id))


@always_inline
def max_u(a: GpuU32, b: GpuU32) -> GpuU32:
    return GpuU32(a.mod_addr, _mod(a.mod_addr)[].umax(a.id, b.id))


@always_inline
def mix(a: GpuF32, b: GpuF32, t: GpuF32) -> GpuF32:
    return fma_f(b - a, t, a)


@always_inline
def mix_vec3(a: GpuVec3, b: GpuVec3, t: GpuF32) -> GpuVec3:
    return GpuVec3(
        mix(a.x(), b.x(), t),
        mix(a.y(), b.y(), t),
        mix(a.z(), b.z(), t),
    )


@always_inline
def select_f(cond: GpuBool, yes: GpuF32, no: GpuF32) -> GpuF32:
    return GpuF32(cond.mod_addr, _mod(cond.mod_addr)[].select_f(cond.id, yes.id, no.id))


@always_inline
def select_u(cond: GpuBool, yes: GpuU32, no: GpuU32) -> GpuU32:
    return GpuU32(cond.mod_addr, _mod(cond.mod_addr)[].select_u(cond.id, yes.id, no.id))


@always_inline
def select_vec3(cond: GpuBool, yes: GpuVec3, no: GpuVec3) -> GpuVec3:
    return GpuVec3(
        select_f(cond, yes.x(), no.x()),
        select_f(cond, yes.y(), no.y()),
        select_f(cond, yes.z(), no.z()),
    )


@always_inline
def select_vec4(cond: GpuBool, yes: GpuVec4, no: GpuVec4) -> GpuVec4:
    return GpuVec4(
        select_f(cond, yes.x(), no.x()),
        select_f(cond, yes.y(), no.y()),
        select_f(cond, yes.z(), no.z()),
        select_f(cond, yes.w(), no.w()),
    )


@always_inline
def sample_grad(
    bindless: BindlessTex2D,
    tex_idx: GpuU32,
    uv: GpuVec2,
    ddx: GpuVec2,
    ddy: GpuVec2,
) -> GpuVec4:
    """Explicit ray-differential (`ddx`/`ddy`) 16-bit bindless texture sample."""
    return bindless.sample_grad(tex_idx, uv, ddx, ddy)


@always_inline
def sample_grad(
    mut dsl: ShaderDsl,
    bindless: BindlessTex2D,
    tex_idx: GpuU32,
    uv: GpuVec2,
    ddx: GpuVec2,
    ddy: GpuVec2,
) -> GpuVec4:
    return bindless.sample_grad(tex_idx, uv, ddx, ddy)


@always_inline
def _cell_and_fract_1024(v: GpuF32) -> Tuple[GpuU32, GpuF32]:
    var w = max_f(v - floor_f(v * Float32(1.0 / 1024.0)) * Float32(1024.0), Float32(0.0))
    var fl = floor_f(w)
    var f = clamp_f(w - fl, Float32(0.0), Float32(1.0))
    var c = fl.saturate_u32() & UInt32(1023)
    return (c, f)


@always_inline
def _hash_u32_mix(h_in: GpuU32) -> GpuU32:
    var h = h_in ^ (h_in >> UInt32(16))
    h = h * UInt32(0x85EBCA6B)
    h = h ^ (h >> UInt32(13))
    h = h * UInt32(0xC2B2AE35)
    h = h ^ (h >> UInt32(16))
    return h


@always_inline
def _hash3_f01(ix: GpuU32, iy: GpuU32, iz: GpuU32, seed: UInt32 = 0x9E3779B9) -> GpuF32:
    var h = _hash_u32_mix(
        (ix * UInt32(0x85EBCA6B)) ^ (iy * UInt32(0xC2B2AE35)) ^ (iz * UInt32(0x165667B1)) ^ seed
    )
    return (h & UInt32(0x00FFFFFF)).to_f32() * Float32(1.0 / 16777216.0)


@always_inline
def smoothstep(edge0: GpuF32, edge1: GpuF32, x: GpuF32) -> GpuF32:
    var m = _mod(x.mod_addr)
    var diff = edge1 - edge0
    var is_deg = abs_f(diff).lt(Float32(1e-6))
    var safe_diff = select_f(is_deg, GpuF32(x.mod_addr, m[].float(1.0)), diff)
    var t = saturate((x - edge0) / safe_diff)
    var sm = t * t * (Float32(3.0) - Float32(2.0) * t)
    var deg = select_f(
        x.ge(edge1),
        GpuF32(x.mod_addr, m[].float(1.0)),
        GpuF32(x.mod_addr, m[].float(0.0)),
    )
    return select_f(is_deg, deg, sm)


@always_inline
def smoothstep(mut dsl: ShaderDsl, edge0: GpuF32, edge1: GpuF32, x: GpuF32) -> GpuF32:
    return smoothstep(edge0, edge1, x)


@always_inline
def smoothstep(edge0: Float32, edge1: Float32, x: GpuF32) -> GpuF32:
    var m = _mod(x.mod_addr)
    return smoothstep(GpuF32(x.mod_addr, m[].float(edge0)), GpuF32(x.mod_addr, m[].float(edge1)), x)


@always_inline
def smoothstep(mut dsl: ShaderDsl, edge0: Float32, edge1: Float32, x: GpuF32) -> GpuF32:
    return smoothstep(dsl.f32(edge0), dsl.f32(edge1), x)


@always_inline
def fresnel(normal: GpuVec3, view_dir: GpuVec3, power: GpuF32) -> GpuF32:
    var m = _mod(normal.mod_addr)
    var zero = GpuF32(normal.mod_addr, m[].float(0.0))
    var ndv = saturate(dot(normalize(normal), normalize(view_dir)))
    var base = max_f(Float32(1.0) - ndv, Float32(0.0))
    var safe_base = max_f(base, Float32(1e-6))
    var safe_pow = max_f(power, Float32(1e-3))
    var res = pow_f(safe_base, safe_pow)
    return select_f(base.lt(Float32(1e-5)), zero, res)


@always_inline
def fresnel(normal: GpuVec3, view_dir: GpuVec3, power: Float32 = 5.0) -> GpuF32:
    var m = _mod(normal.mod_addr)
    return fresnel(normal, view_dir, GpuF32(normal.mod_addr, m[].float(power)))


@always_inline
def fresnel(mut dsl: ShaderDsl, normal: GpuVec3, view_dir: GpuVec3, power: GpuF32) -> GpuF32:
    return fresnel(normal, view_dir, power)


@always_inline
def fresnel(mut dsl: ShaderDsl, normal: GpuVec3, view_dir: GpuVec3, power: Float32 = 5.0) -> GpuF32:
    return fresnel(normal, view_dir, dsl.f32(power))


@always_inline
def cosine_palette(t: GpuF32, a: GpuVec3, b: GpuVec3, c: GpuVec3, d: GpuVec3) -> GpuVec3:
    var phase = (c * t + d) * Float32(6.28318530718)
    var cs = GpuVec3(cos_f(phase.x()), cos_f(phase.y()), cos_f(phase.z()))
    return a + b * cs


@always_inline
def cosine_palette(mut dsl: ShaderDsl, t: GpuF32, a: GpuVec3, b: GpuVec3, c: GpuVec3, d: GpuVec3) -> GpuVec3:
    return cosine_palette(t, a, b, c, d)


def noise3d(pos: GpuVec3) -> GpuF32:
    var cx_fx = _cell_and_fract_1024(pos.x())
    var cy_fy = _cell_and_fract_1024(pos.y())
    var cz_fz = _cell_and_fract_1024(pos.z())
    var ix0 = cx_fx[0]
    var iy0 = cy_fy[0]
    var iz0 = cz_fz[0]
    var ix1 = (ix0 + UInt32(1)) & UInt32(1023)
    var iy1 = (iy0 + UInt32(1)) & UInt32(1023)
    var iz1 = (iz0 + UInt32(1)) & UInt32(1023)
    var fx = cx_fx[1]
    var fy = cy_fy[1]
    var fz = cz_fz[1]
    var ux = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
    var uy = fy * fy * (Float32(3.0) - Float32(2.0) * fy)
    var uz = fz * fz * (Float32(3.0) - Float32(2.0) * fz)

    var n000 = _hash3_f01(ix0, iy0, iz0)
    var n100 = _hash3_f01(ix1, iy0, iz0)
    var n010 = _hash3_f01(ix0, iy1, iz0)
    var n110 = _hash3_f01(ix1, iy1, iz0)
    var n001 = _hash3_f01(ix0, iy0, iz1)
    var n101 = _hash3_f01(ix1, iy0, iz1)
    var n011 = _hash3_f01(ix0, iy1, iz1)
    var n111 = _hash3_f01(ix1, iy1, iz1)

    var nx00 = mix(n000, n100, ux)
    var nx10 = mix(n010, n110, ux)
    var nx01 = mix(n001, n101, ux)
    var nx11 = mix(n011, n111, ux)
    var nxy0 = mix(nx00, nx10, uy)
    var nxy1 = mix(nx01, nx11, uy)
    var val = mix(nxy0, nxy1, uz)
    return val * Float32(2.0) - Float32(1.0)


@always_inline
def noise3d(mut dsl: ShaderDsl, pos: GpuVec3) -> GpuF32:
    return noise3d(pos)


def fbm(pos: GpuVec3, octaves: Int = 4, lacunarity: Float32 = 2.0, gain: Float32 = 0.5) -> GpuF32:
    var n_oct = max(1, min(8, octaves))
    var m = _mod(pos.mod_addr)
    var sum_v = GpuF32(pos.mod_addr, m[].float(0.0))
    var amp = Float32(1.0)
    var amp_sum = Float32(0.0)
    var p = pos
    for o in range(n_oct):
        var off = Float32(o) * Float32(19.31)
        var p_off = p + GpuVec3(
            GpuF32(pos.mod_addr, m[].float(off)),
            GpuF32(pos.mod_addr, m[].float(off * Float32(0.73))),
            GpuF32(pos.mod_addr, m[].float(off * Float32(1.17))),
        )
        sum_v = sum_v + noise3d(p_off) * amp
        amp_sum += amp
        amp *= gain
        p = p * lacunarity
    var inv_amp = Float32(1.0) / max(Float32(1e-5), amp_sum)
    return sum_v * inv_amp


@always_inline
def fbm(
    mut dsl: ShaderDsl,
    pos: GpuVec3,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
) -> GpuF32:
    return fbm(pos, octaves=octaves, lacunarity=lacunarity, gain=gain)


def voronoi(uv: GpuVec2) -> GpuF32:
    var m = _mod(uv.mod_addr)
    var cx_fx = _cell_and_fract_1024(uv.x())
    var cy_fy = _cell_and_fract_1024(uv.y())
    var ix = cx_fx[0]
    var iy = cy_fy[0]
    var fx = cx_fx[1]
    var fy = cy_fy[1]
    var iz = GpuU32(uv.mod_addr, m[].uint(0))
    var min_d2 = GpuF32(uv.mod_addr, m[].float(8.0))
    for dy in range(-1, 2):
        var ny = (iy + UInt32(1024 + dy)) & UInt32(1023)
        var base_y = Float32(dy)
        for dx in range(-1, 2):
            var nx = (ix + UInt32(1024 + dx)) & UInt32(1023)
            var base_x = Float32(dx)
            var jx = _hash3_f01(nx, ny, iz, UInt32(0x9E3779B9))
            var jy = _hash3_f01(nx, ny, iz, UInt32(0x85EBCA6B))
            var rx = GpuF32(uv.mod_addr, m[].float(base_x)) + jx - fx
            var ry = GpuF32(uv.mod_addr, m[].float(base_y)) + jy - fy
            var d2 = rx * rx + ry * ry
            min_d2 = min_f(min_d2, d2)
    return sqrt_f(max_f(min_d2, Float32(0.0)))


@always_inline
def voronoi(mut dsl: ShaderDsl, uv: GpuVec2) -> GpuF32:
    return voronoi(uv)


def voronoi(pos: GpuVec3) -> GpuF32:
    var m = _mod(pos.mod_addr)
    var cx_fx = _cell_and_fract_1024(pos.x())
    var cy_fy = _cell_and_fract_1024(pos.y())
    var cz_fz = _cell_and_fract_1024(pos.z())
    var ix = cx_fx[0]
    var iy = cy_fy[0]
    var iz = cz_fz[0]
    var fx = cx_fx[1]
    var fy = cy_fy[1]
    var fz = cz_fz[1]
    var min_d2 = GpuF32(pos.mod_addr, m[].float(12.0))
    for dz in range(-1, 2):
        var nz = (iz + UInt32(1024 + dz)) & UInt32(1023)
        var base_z = Float32(dz)
        for dy in range(-1, 2):
            var ny = (iy + UInt32(1024 + dy)) & UInt32(1023)
            var base_y = Float32(dy)
            for dx in range(-1, 2):
                var nx = (ix + UInt32(1024 + dx)) & UInt32(1023)
                var base_x = Float32(dx)
                var jx = _hash3_f01(nx, ny, nz, UInt32(0x9E3779B9))
                var jy = _hash3_f01(nx, ny, nz, UInt32(0x85EBCA6B))
                var jz = _hash3_f01(nx, ny, nz, UInt32(0xC2B2AE35))
                var rx = GpuF32(pos.mod_addr, m[].float(base_x)) + jx - fx
                var ry = GpuF32(pos.mod_addr, m[].float(base_y)) + jy - fy
                var rz = GpuF32(pos.mod_addr, m[].float(base_z)) + jz - fz
                var d2 = rx * rx + ry * ry + rz * rz
                min_d2 = min_f(min_d2, d2)
    return sqrt_f(max_f(min_d2, Float32(0.0)))


@always_inline
def voronoi(mut dsl: ShaderDsl, pos: GpuVec3) -> GpuF32:
    return voronoi(pos)


@always_inline
def _triplanar_weights(normal: GpuVec3) -> GpuVec3:
    var m = _mod(normal.mod_addr)
    var ax = abs_f(normal.x())
    var ay = abs_f(normal.y())
    var az = abs_f(normal.z())
    var px = ax * ax * ax * ax
    var py = ay * ay * ay * ay
    var pz = az * az * az * az
    var w_sum = px + py + pz
    var is_zero = w_sum.lt(Float32(1e-5))
    var third = GpuF32(normal.mod_addr, m[].float(Float32(1.0 / 3.0)))
    var safe_sum = select_f(is_zero, GpuF32(normal.mod_addr, m[].float(1.0)), w_sum)
    var inv = Float32(1.0) / safe_sum
    var wx = select_f(is_zero, third, px * inv)
    var wy = select_f(is_zero, third, py * inv)
    var wz = select_f(is_zero, third, pz * inv)
    return GpuVec3(wx, wy, wz)


def triplanar(
    bindless: BindlessTex2D,
    tex_idx: GpuU32,
    world_pos: GpuVec3,
    normal: GpuVec3,
    scale: GpuF32,
) -> GpuVec4:
    var m = _mod(world_pos.mod_addr)
    var w = _triplanar_weights(normal)
    var p = world_pos * scale
    var zero_lod = GpuF32(world_pos.mod_addr, m[].float(0.0))
    var sx = bindless.sample_lod(tex_idx, GpuVec2(p.z(), p.y()), zero_lod)
    var sy = bindless.sample_lod(tex_idx, GpuVec2(p.x(), p.z()), zero_lod)
    var sz = bindless.sample_lod(tex_idx, GpuVec2(p.x(), p.y()), zero_lod)
    return sx * w.x() + sy * w.y() + sz * w.z()


@always_inline
def triplanar(
    bindless: BindlessTex2D,
    tex_idx: GpuU32,
    world_pos: GpuVec3,
    normal: GpuVec3,
    scale: Float32 = 1.0,
) -> GpuVec4:
    var m = _mod(world_pos.mod_addr)
    return triplanar(bindless, tex_idx, world_pos, normal, GpuF32(world_pos.mod_addr, m[].float(scale)))


@always_inline
def triplanar(
    mut dsl: ShaderDsl,
    bindless: BindlessTex2D,
    tex_idx: GpuU32,
    world_pos: GpuVec3,
    normal: GpuVec3,
    scale: GpuF32,
) -> GpuVec4:
    return triplanar(bindless, tex_idx, world_pos, normal, scale)


@always_inline
def triplanar(
    mut dsl: ShaderDsl,
    bindless: BindlessTex2D,
    tex_idx: GpuU32,
    world_pos: GpuVec3,
    normal: GpuVec3,
    scale: Float32 = 1.0,
) -> GpuVec4:
    return triplanar(bindless, tex_idx, world_pos, normal, dsl.f32(scale))


def triplanar(pos: GpuVec3, normal: GpuVec3, scale: GpuF32) -> GpuF32:
    var m = _mod(pos.mod_addr)
    var w = _triplanar_weights(normal)
    var p = pos * scale
    var nx = noise3d(GpuVec3(p.z(), p.y(), GpuF32(pos.mod_addr, m[].float(11.3))))
    var ny = noise3d(GpuVec3(p.x(), p.z(), GpuF32(pos.mod_addr, m[].float(27.7))))
    var nz = noise3d(GpuVec3(p.x(), p.y(), GpuF32(pos.mod_addr, m[].float(43.1))))
    return nx * w.x() + ny * w.y() + nz * w.z()


@always_inline
def triplanar(pos: GpuVec3, normal: GpuVec3, scale: Float32 = 1.0) -> GpuF32:
    var m = _mod(pos.mod_addr)
    return triplanar(pos, normal, GpuF32(pos.mod_addr, m[].float(scale)))


@always_inline
def triplanar(
    mut dsl: ShaderDsl,
    pos: GpuVec3,
    normal: GpuVec3,
    scale: GpuF32,
) -> GpuF32:
    return triplanar(pos, normal, scale)


@always_inline
def triplanar(
    mut dsl: ShaderDsl,
    pos: GpuVec3,
    normal: GpuVec3,
    scale: Float32 = 1.0,
) -> GpuF32:
    return triplanar(pos, normal, dsl.f32(scale))


# ============================================================================
# 6. Typed 16-Float `ShaderParamBlock` (TweakPanel + Studio/MCP/Web Metadata)
# ============================================================================

def _json_escape(s: String) -> String:
    var out = String()
    var b = s.as_bytes()
    for i in range(len(b)):
        var c = b[i]
        if c == 34:  # '"'
            out += '\\"'
        elif c == 92:  # '\\'
            out += "\\\\"
        elif c == 10:
            out += "\\n"
        elif c == 13:
            out += "\\r"
        elif c == 9:
            out += "\\t"
        else:
            out += String(s[byte=i : i + 1])
    return out^


def _fmt_json_f32(v: Float32) -> String:
    if not isfinite(v):
        return String("0.0")
    if v == Float32(0.0):
        return String("0.0")
    return String(Float64(v))


@fieldwise_init
struct ShaderParamSpec(Copyable, Movable):
    """Typed parameter metadata for a 16-float shader parameter block."""
    var name: String
    var kind: Int
    var slot: Int
    var default_x: Float32
    var default_y: Float32
    var default_z: Float32
    var min_val: Float32
    var max_val: Float32
    var step: Float32

    def float_count(self) -> Int:
        return 1 if self.kind == SHADER_PARAM_KIND_FLOAT else 3

    def kind_name(self) -> String:
        if self.kind == SHADER_PARAM_KIND_VEC3:
            return String("vec3")
        if self.kind == SHADER_PARAM_KIND_COLOR:
            return String("color")
        return String("float")


struct ShaderParamBlock(Copyable, Movable):
    """Typed 16-float shader parameter block with F6 `TweakPanel` & JSON metadata binding."""
    var specs: List[ShaderParamSpec]
    var values: Array[Float32, SHADER_PARAM_MAX_FLOATS]
    var used_floats: Int

    def __init__(out self):
        self.specs = List[ShaderParamSpec]()
        self.values = Array[Float32, SHADER_PARAM_MAX_FLOATS](fill=Float32(0.0))
        self.used_floats = 0

    def find(self, name: String) -> Int:
        for i in range(len(self.specs)):
            if self.specs[i].name == name:
                return i
        return -1

    def param_float(
        mut self,
        name: String,
        default: Float32 = 0.0,
        min_val: Float32 = 0.0,
        max_val: Float32 = 1.0,
        step: Float32 = 0.0,
    ) -> Int:
        """Allocates 1 float slot in `[0..15]`. Re-registering `name` returns its existing slot."""
        var existing = self.find(name)
        if existing >= 0:
            return self.specs[existing].slot
        if self.used_floats + 1 > SHADER_PARAM_MAX_FLOATS:
            return -1
        var lo = min(min_val, max_val)
        var hi = max(min_val, max_val)
        var d = max(lo, min(hi, default)) if isfinite(default) else lo
        var slot = self.used_floats
        self.used_floats += 1
        self.values[slot] = d
        self.specs.append(
            ShaderParamSpec(
                name,
                SHADER_PARAM_KIND_FLOAT,
                slot,
                d,
                Float32(0.0),
                Float32(0.0),
                lo,
                hi,
                max(Float32(0.0), step),
            )
        )
        return slot

    def param_vec3(
        mut self,
        name: String,
        default: Vec3 = Vec3(0.0, 0.0, 0.0),
        min_val: Float32 = -10.0,
        max_val: Float32 = 10.0,
        step: Float32 = 0.0,
    ) -> Int:
        """Allocates 3 contiguous float slots in `[0..15]` for a typed `vec3` parameter."""
        var existing = self.find(name)
        if existing >= 0:
            return self.specs[existing].slot
        if self.used_floats + 3 > SHADER_PARAM_MAX_FLOATS:
            return -1
        var lo = min(min_val, max_val)
        var hi = max(min_val, max_val)
        var dx = max(lo, min(hi, default.x)) if isfinite(default.x) else lo
        var dy = max(lo, min(hi, default.y)) if isfinite(default.y) else lo
        var dz = max(lo, min(hi, default.z)) if isfinite(default.z) else lo
        var slot = self.used_floats
        self.used_floats += 3
        self.values[slot] = dx
        self.values[slot + 1] = dy
        self.values[slot + 2] = dz
        self.specs.append(
            ShaderParamSpec(
                name,
                SHADER_PARAM_KIND_VEC3,
                slot,
                dx,
                dy,
                dz,
                lo,
                hi,
                max(Float32(0.0), step),
            )
        )
        return slot

    def param_color(
        mut self,
        name: String,
        default_rgb: Vec3 = Vec3(1.0, 1.0, 1.0),
    ) -> Int:
        """Allocates 3 contiguous float slots in `[0..15]` for an RGB `[0, 1]` color parameter."""
        var existing = self.find(name)
        if existing >= 0:
            return self.specs[existing].slot
        if self.used_floats + 3 > SHADER_PARAM_MAX_FLOATS:
            return -1
        var r = max(Float32(0.0), min(Float32(1.0), default_rgb.x)) if isfinite(default_rgb.x) else Float32(1.0)
        var g = max(Float32(0.0), min(Float32(1.0), default_rgb.y)) if isfinite(default_rgb.y) else Float32(1.0)
        var b = max(Float32(0.0), min(Float32(1.0), default_rgb.z)) if isfinite(default_rgb.z) else Float32(1.0)
        var slot = self.used_floats
        self.used_floats += 3
        self.values[slot] = r
        self.values[slot + 1] = g
        self.values[slot + 2] = b
        self.specs.append(
            ShaderParamSpec(
                name,
                SHADER_PARAM_KIND_COLOR,
                slot,
                r,
                g,
                b,
                Float32(0.0),
                Float32(1.0),
                Float32(0.01),
            )
        )
        return slot

    def get_float(self, name: String) -> Float32:
        var idx = self.find(name)
        if idx < 0:
            return Float32(0.0)
        return self.values[self.specs[idx].slot]

    def set_float(mut self, name: String, value: Float32) -> Bool:
        var idx = self.find(name)
        if idx < 0 or not isfinite(value):
            return False
        ref sp = self.specs[idx]
        if sp.kind != SHADER_PARAM_KIND_FLOAT:
            return False
        self.values[sp.slot] = max(sp.min_val, min(sp.max_val, value))
        return True

    def get_vec3(self, name: String) -> Vec3:
        var idx = self.find(name)
        if idx < 0:
            return Vec3(0.0, 0.0, 0.0)
        var s = self.specs[idx].slot
        if s + 2 >= SHADER_PARAM_MAX_FLOATS:
            return Vec3(0.0, 0.0, 0.0)
        return Vec3(self.values[s], self.values[s + 1], self.values[s + 2])

    def set_vec3(mut self, name: String, v: Vec3) -> Bool:
        var idx = self.find(name)
        if idx < 0 or not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
            return False
        ref sp = self.specs[idx]
        if sp.kind == SHADER_PARAM_KIND_FLOAT or sp.slot + 2 >= SHADER_PARAM_MAX_FLOATS:
            return False
        self.values[sp.slot] = max(sp.min_val, min(sp.max_val, v.x))
        self.values[sp.slot + 1] = max(sp.min_val, min(sp.max_val, v.y))
        self.values[sp.slot + 2] = max(sp.min_val, min(sp.max_val, v.z))
        return True

    def get_color(self, name: String) -> Vec3:
        return self.get_vec3(name)

    def set_color(mut self, name: String, rgb: Vec3) -> Bool:
        return self.set_vec3(name, rgb)

    def reset_defaults(mut self):
        for i in range(SHADER_PARAM_MAX_FLOATS):
            self.values[i] = Float32(0.0)
        for i in range(len(self.specs)):
            ref sp = self.specs[i]
            if sp.kind == SHADER_PARAM_KIND_FLOAT:
                self.values[sp.slot] = sp.default_x
            elif sp.slot + 2 < SHADER_PARAM_MAX_FLOATS:
                self.values[sp.slot] = sp.default_x
                self.values[sp.slot + 1] = sp.default_y
                self.values[sp.slot + 2] = sp.default_z

    def pack_words(self) -> List[UInt32]:
        """Packs all 16 float slots into bit-exact `UInt32` words for GPU SSBO / UBO upload."""
        var out = List[UInt32](capacity=SHADER_PARAM_MAX_FLOATS)
        for i in range(SHADER_PARAM_MAX_FLOATS):
            var v = self.values[i] if isfinite(self.values[i]) else Float32(0.0)
            out.append(bitcast[DType.uint32](v))
        return out^

    def _tweak_key(self, prefix: String, name: String) -> String:
        if prefix.byte_length() == 0 or name.find(".").or_else(-1) >= 0:
            return name
        return prefix + "." + name

    def register_into_tweak_panel(self, mut panel: TweakPanel, prefix: String = "shader") -> Int:
        """Auto-registers every declared parameter into Flint's F6 `TweakPanel`."""
        var registered = 0
        for i in range(len(self.specs)):
            ref sp = self.specs[i]
            var key = self._tweak_key(prefix, sp.name)
            if sp.kind == SHADER_PARAM_KIND_FLOAT:
                _ = panel.number(key, sp.default_x, sp.min_val, sp.max_val, sp.step)
                registered += 1
            elif sp.kind == SHADER_PARAM_KIND_COLOR:
                _ = panel.color(key, Vec3(sp.default_x, sp.default_y, sp.default_z))
                registered += 1
            elif sp.kind == SHADER_PARAM_KIND_VEC3:
                _ = panel.vec3(key, Vec3(sp.default_x, sp.default_y, sp.default_z), sp.min_val, sp.max_val, sp.step)
                registered += 1
        return registered

    def sync_from_tweak_panel(mut self, panel: TweakPanel, prefix: String = "shader") -> Bool:
        """Pulls live F6 `TweakPanel` values into this block's 16-float array. Returns True if changed."""
        var changed = False
        for i in range(len(self.specs)):
            ref sp = self.specs[i]
            var key = self._tweak_key(prefix, sp.name)
            if sp.kind == SHADER_PARAM_KIND_FLOAT:
                if panel.find(key) >= 0:
                    var nv = max(sp.min_val, min(sp.max_val, panel.get(key)))
                    if nv != self.values[sp.slot]:
                        self.values[sp.slot] = nv
                        changed = True
            elif sp.kind == SHADER_PARAM_KIND_COLOR:
                if panel.find(key + ".r") >= 0:
                    var nc = panel.get_color(key)
                    var r = max(Float32(0.0), min(Float32(1.0), nc.x))
                    var g = max(Float32(0.0), min(Float32(1.0), nc.y))
                    var b = max(Float32(0.0), min(Float32(1.0), nc.z))
                    if r != self.values[sp.slot] or g != self.values[sp.slot + 1] or b != self.values[sp.slot + 2]:
                        self.values[sp.slot] = r
                        self.values[sp.slot + 1] = g
                        self.values[sp.slot + 2] = b
                        changed = True
            elif sp.kind == SHADER_PARAM_KIND_VEC3:
                if panel.find(key + ".x") >= 0:
                    var nv3 = panel.get_vec3(key)
                    var x = max(sp.min_val, min(sp.max_val, nv3.x))
                    var y = max(sp.min_val, min(sp.max_val, nv3.y))
                    var z = max(sp.min_val, min(sp.max_val, nv3.z))
                    if x != self.values[sp.slot] or y != self.values[sp.slot + 1] or z != self.values[sp.slot + 2]:
                        self.values[sp.slot] = x
                        self.values[sp.slot + 1] = y
                        self.values[sp.slot + 2] = z
                        changed = True
        return changed

    def to_metadata_json(self) -> String:
        """Serializes typed parameter metadata as deterministic JSON for Studio / MCP / Web."""
        var s = String('{"used_floats":') + String(self.used_floats)
        s += ',"max_floats":' + String(SHADER_PARAM_MAX_FLOATS) + ',"params":['
        for i in range(len(self.specs)):
            if i > 0:
                s += ","
            ref sp = self.specs[i]
            s += '{"name":"' + _json_escape(sp.name) + '"'
            s += ',"kind":"' + sp.kind_name() + '"'
            s += ',"slot":' + String(sp.slot)
            s += ',"count":' + String(sp.float_count())
            if sp.kind == SHADER_PARAM_KIND_FLOAT:
                s += ',"default":' + _fmt_json_f32(sp.default_x)
                s += ',"value":' + _fmt_json_f32(self.values[sp.slot])
            else:
                s += ',"default":[' + _fmt_json_f32(sp.default_x) + "," + _fmt_json_f32(sp.default_y) + "," + _fmt_json_f32(sp.default_z) + "]"
                s += ',"value":[' + _fmt_json_f32(self.values[sp.slot]) + "," + _fmt_json_f32(self.values[sp.slot + 1]) + "," + _fmt_json_f32(self.values[sp.slot + 2]) + "]"
            s += ',"min":' + _fmt_json_f32(sp.min_val)
            s += ',"max":' + _fmt_json_f32(sp.max_val)
            s += ',"step":' + _fmt_json_f32(sp.step) + "}"
        s += "]}"
        return s^


# ============================================================================
# 7. Inspectable Structured SSA IR (`ShaderIrInst`, `ShaderIrGraph`)
# ============================================================================

comptime IR_TYPE_VOID: Int = 0
comptime IR_TYPE_BOOL: Int = 1
comptime IR_TYPE_U32: Int = 2
comptime IR_TYPE_F32: Int = 3
comptime IR_TYPE_VEC2: Int = 4
comptime IR_TYPE_VEC3: Int = 5
comptime IR_TYPE_VEC4: Int = 6
comptime IR_TYPE_UVEC2: Int = 7
comptime IR_TYPE_PTR: Int = 8
comptime IR_TYPE_I32: Int = 9
comptime IR_TYPE_MAT4: Int = 10

comptime IR_STAGE_SURFACE: Int = 0
comptime IR_STAGE_COMPUTE: Int = 1
comptime IR_STAGE_VERTEX: Int = 2
comptime IR_STAGE_FRAGMENT: Int = 3

comptime IR_OP_NOP: Int = 0
comptime IR_OP_CONST_F32: Int = 1
comptime IR_OP_CONST_U32: Int = 2
comptime IR_OP_CONST_BOOL: Int = 3
comptime IR_OP_INPUT: Int = 4
comptime IR_OP_PARAM_F32: Int = 5
comptime IR_OP_VAR_F32: Int = 6
comptime IR_OP_VAR_U32: Int = 7
comptime IR_OP_LOAD_VAR: Int = 8
comptime IR_OP_STORE_VAR: Int = 9

comptime IR_OP_FNEG: Int = 10
comptime IR_OP_FADD: Int = 11
comptime IR_OP_FSUB: Int = 12
comptime IR_OP_FMUL: Int = 13
comptime IR_OP_FDIV: Int = 14
comptime IR_OP_FMA: Int = 15
comptime IR_OP_FABS: Int = 16
comptime IR_OP_FLOOR: Int = 17
comptime IR_OP_FRACT: Int = 18
comptime IR_OP_SIN: Int = 19
comptime IR_OP_COS: Int = 20
comptime IR_OP_ATAN2: Int = 21
comptime IR_OP_POW: Int = 22
comptime IR_OP_EXP2: Int = 23
comptime IR_OP_LOG2: Int = 24
comptime IR_OP_SQRT: Int = 25
comptime IR_OP_RSQRT: Int = 26
comptime IR_OP_FMIN: Int = 27
comptime IR_OP_FMAX: Int = 28
comptime IR_OP_FCLAMP: Int = 29

comptime IR_OP_IADD: Int = 30
comptime IR_OP_ISUB: Int = 31
comptime IR_OP_IMUL: Int = 32
comptime IR_OP_UDIV: Int = 33
comptime IR_OP_UMOD: Int = 34
comptime IR_OP_BIT_AND: Int = 35
comptime IR_OP_BIT_OR: Int = 36
comptime IR_OP_BIT_XOR: Int = 37
comptime IR_OP_SHL: Int = 38
comptime IR_OP_SHR: Int = 39
comptime IR_OP_SAR: Int = 40
comptime IR_OP_UMIN: Int = 41
comptime IR_OP_UMAX: Int = 42

comptime IR_OP_U_TO_F: Int = 43
comptime IR_OP_S_TO_F: Int = 44
comptime IR_OP_F_TO_U: Int = 45
comptime IR_OP_BITCAST_F32: Int = 46
comptime IR_OP_BITCAST_U32: Int = 47

comptime IR_OP_IEQ: Int = 50
comptime IR_OP_INE: Int = 51
comptime IR_OP_ULT: Int = 52
comptime IR_OP_UGE: Int = 53
comptime IR_OP_FLT: Int = 54
comptime IR_OP_FGT: Int = 55
comptime IR_OP_FGE: Int = 56
comptime IR_OP_LOGICAL_AND: Int = 57
comptime IR_OP_LOGICAL_OR: Int = 58
comptime IR_OP_LOGICAL_NOT: Int = 59
comptime IR_OP_SELECT_F32: Int = 60
comptime IR_OP_SELECT_U32: Int = 61
comptime IR_OP_FLE: Int = 62

comptime IR_OP_CONSTRUCT_VEC2: Int = 70
comptime IR_OP_CONSTRUCT_VEC3: Int = 71
comptime IR_OP_CONSTRUCT_VEC4: Int = 72
comptime IR_OP_CONSTRUCT_UVEC2: Int = 73
comptime IR_OP_EXTRACT: Int = 74
comptime IR_OP_SAMPLE_LOD: Int = 75
comptime IR_OP_SAMPLE_GRAD: Int = 76

comptime IR_OP_IF_BEGIN: Int = 80
comptime IR_OP_ELSE: Int = 81
comptime IR_OP_IF_END: Int = 82
comptime IR_OP_LOOP_BEGIN: Int = 83
comptime IR_OP_BREAK_IF: Int = 84
comptime IR_OP_CONTINUE_IF: Int = 85
comptime IR_OP_LOOP_END: Int = 86
comptime IR_OP_RETURN_IF: Int = 87

comptime IR_OP_RAY_QUERY: Int = 90
comptime IR_OP_BUFFER_OP: Int = 91
comptime IR_OP_STORAGE_LOAD_U32: Int = 92
comptime IR_OP_STORAGE_LOAD_F32: Int = 93
comptime IR_OP_STORAGE_STORE_U32: Int = 94
comptime IR_OP_STORAGE_STORE_F32: Int = 95
comptime IR_OP_LDS_LOAD_U32: Int = 96
comptime IR_OP_LDS_LOAD_F32: Int = 97
comptime IR_OP_LDS_STORE_U32: Int = 98
comptime IR_OP_LDS_STORE_F32: Int = 99
comptime IR_OP_WORKGROUP_BARRIER: Int = 100
comptime IR_OP_GLOBAL_ID_X: Int = 101
comptime IR_OP_GLOBAL_ID_Y: Int = 102
comptime IR_OP_GLOBAL_ID_Z: Int = 103
comptime IR_OP_LOCAL_ID_X: Int = 104
comptime IR_OP_LOCAL_ID_Y: Int = 105
comptime IR_OP_WORKGROUP_ID_X: Int = 106
comptime IR_OP_PUSH_U32: Int = 107
comptime IR_OP_PUSH_F32: Int = 108
comptime IR_OP_ATOMIC_ADD_U32: Int = 109
comptime IR_OP_CONST_I32: Int = 110
comptime IR_OP_SADD: Int = 111
comptime IR_OP_SSUB: Int = 112
comptime IR_OP_SMUL: Int = 113
comptime IR_OP_SLT: Int = 114
comptime IR_OP_SGE: Int = 115
comptime IR_OP_F_TO_S: Int = 116
comptime IR_OP_VEC_DOT: Int = 117
comptime IR_OP_VEC_CROSS: Int = 118
comptime IR_OP_SUBGROUP_ADD_F32: Int = 119
comptime IR_OP_SUBGROUP_ADD_U32: Int = 120
comptime IR_OP_SUBGROUP_BALLOT: Int = 121
comptime IR_OP_SUBGROUP_ELECT: Int = 122
comptime IR_OP_STAGE_INPUT: Int = 123
comptime IR_OP_STAGE_OUTPUT: Int = 124
comptime IR_OP_MAT4_CONSTRUCT: Int = 125
comptime IR_OP_MAT4_MUL_VEC4: Int = 126
comptime IR_OP_MAT4_MUL_MAT4: Int = 127
comptime IR_OP_IMAGE_LOAD_RGBA: Int = 128
comptime IR_OP_IMAGE_STORE_RGBA: Int = 129
comptime IR_OP_SAMPLE_2D: Int = 130
comptime IR_OP_SPEC_CONST_BOOL: Int = 131
comptime IR_OP_SPEC_CONST_U32: Int = 132
comptime IR_OP_MEMORY_BARRIER: Int = 133
comptime IR_OP_PACK_F16X2: Int = 134
comptime IR_OP_UNPACK_F16X2: Int = 135


struct IrOp:
    """Typed opcode namespace for `ShaderIrGraph` v2 IR-first shader graphs."""
    comptime NOP = IR_OP_NOP
    comptime CONST_F32 = IR_OP_CONST_F32
    comptime CONST_U32 = IR_OP_CONST_U32
    comptime CONST_I32 = IR_OP_CONST_I32
    comptime CONST_BOOL = IR_OP_CONST_BOOL
    comptime INPUT = IR_OP_INPUT
    comptime PARAM_F32 = IR_OP_PARAM_F32
    comptime FADD = IR_OP_FADD
    comptime FSUB = IR_OP_FSUB
    comptime FMUL = IR_OP_FMUL
    comptime FDIV = IR_OP_FDIV
    comptime FMA = IR_OP_FMA
    comptime IADD = IR_OP_IADD
    comptime ISUB = IR_OP_ISUB
    comptime IMUL = IR_OP_IMUL
    comptime SADD = IR_OP_SADD
    comptime SSUB = IR_OP_SSUB
    comptime SMUL = IR_OP_SMUL
    comptime SLT = IR_OP_SLT
    comptime SGE = IR_OP_SGE
    comptime F_TO_S = IR_OP_F_TO_S
    comptime CONSTRUCT_VEC2 = IR_OP_CONSTRUCT_VEC2
    comptime CONSTRUCT_VEC3 = IR_OP_CONSTRUCT_VEC3
    comptime CONSTRUCT_VEC4 = IR_OP_CONSTRUCT_VEC4
    comptime EXTRACT = IR_OP_EXTRACT
    comptime VEC_DOT = IR_OP_VEC_DOT
    comptime VEC_CROSS = IR_OP_VEC_CROSS
    comptime SUBGROUP_ADD_F32 = IR_OP_SUBGROUP_ADD_F32
    comptime SUBGROUP_ADD_U32 = IR_OP_SUBGROUP_ADD_U32
    comptime SUBGROUP_BALLOT = IR_OP_SUBGROUP_BALLOT
    comptime SUBGROUP_ELECT = IR_OP_SUBGROUP_ELECT
    comptime STAGE_INPUT = IR_OP_STAGE_INPUT
    comptime STAGE_OUTPUT = IR_OP_STAGE_OUTPUT
    comptime STORAGE_LOAD_U32 = IR_OP_STORAGE_LOAD_U32
    comptime STORAGE_LOAD_F32 = IR_OP_STORAGE_LOAD_F32
    comptime STORAGE_STORE_U32 = IR_OP_STORAGE_STORE_U32
    comptime STORAGE_STORE_F32 = IR_OP_STORAGE_STORE_F32
    comptime LDS_LOAD_U32 = IR_OP_LDS_LOAD_U32
    comptime LDS_LOAD_F32 = IR_OP_LDS_LOAD_F32
    comptime LDS_STORE_U32 = IR_OP_LDS_STORE_U32
    comptime LDS_STORE_F32 = IR_OP_LDS_STORE_F32
    comptime WORKGROUP_BARRIER = IR_OP_WORKGROUP_BARRIER
    comptime GLOBAL_ID_X = IR_OP_GLOBAL_ID_X
    comptime GLOBAL_ID_Y = IR_OP_GLOBAL_ID_Y
    comptime GLOBAL_ID_Z = IR_OP_GLOBAL_ID_Z
    comptime LOCAL_ID_X = IR_OP_LOCAL_ID_X
    comptime LOCAL_ID_Y = IR_OP_LOCAL_ID_Y
    comptime WORKGROUP_ID_X = IR_OP_WORKGROUP_ID_X
    comptime PUSH_U32 = IR_OP_PUSH_U32
    comptime PUSH_F32 = IR_OP_PUSH_F32
    comptime ATOMIC_ADD_U32 = IR_OP_ATOMIC_ADD_U32
    comptime PACK_F16X2 = IR_OP_PACK_F16X2
    comptime UNPACK_F16X2 = IR_OP_UNPACK_F16X2


def ir_type_name(kind: Int) -> String:
    if kind == IR_TYPE_BOOL:
        return String("bool")
    if kind == IR_TYPE_U32:
        return String("u32")
    if kind == IR_TYPE_I32:
        return String("i32")
    if kind == IR_TYPE_F32:
        return String("f32")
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
    if kind == IR_TYPE_PTR:
        return String("ptr")
    return String("void")


def ir_op_name(op: Int) -> String:
    if op == IR_OP_CONST_F32: return String("const_f32")
    if op == IR_OP_CONST_U32: return String("const_u32")
    if op == IR_OP_CONST_BOOL: return String("const_bool")
    if op == IR_OP_INPUT: return String("input")
    if op == IR_OP_PARAM_F32: return String("param_f32")
    if op == IR_OP_VAR_F32: return String("var_f32")
    if op == IR_OP_VAR_U32: return String("var_u32")
    if op == IR_OP_LOAD_VAR: return String("load_var")
    if op == IR_OP_STORE_VAR: return String("store_var")
    if op == IR_OP_FNEG: return String("fneg")
    if op == IR_OP_FADD: return String("fadd")
    if op == IR_OP_FSUB: return String("fsub")
    if op == IR_OP_FMUL: return String("fmul")
    if op == IR_OP_FDIV: return String("fdiv")
    if op == IR_OP_FMA: return String("fma")
    if op == IR_OP_FABS: return String("fabs")
    if op == IR_OP_FLOOR: return String("floor")
    if op == IR_OP_FRACT: return String("fract")
    if op == IR_OP_SIN: return String("sin")
    if op == IR_OP_COS: return String("cos")
    if op == IR_OP_ATAN2: return String("atan2")
    if op == IR_OP_POW: return String("pow")
    if op == IR_OP_EXP2: return String("exp2")
    if op == IR_OP_LOG2: return String("log2")
    if op == IR_OP_SQRT: return String("sqrt")
    if op == IR_OP_RSQRT: return String("rsqrt")
    if op == IR_OP_FMIN: return String("fmin")
    if op == IR_OP_FMAX: return String("fmax")
    if op == IR_OP_FCLAMP: return String("fclamp")
    if op == IR_OP_IADD: return String("iadd")
    if op == IR_OP_ISUB: return String("isub")
    if op == IR_OP_IMUL: return String("imul")
    if op == IR_OP_UDIV: return String("udiv")
    if op == IR_OP_UMOD: return String("umod")
    if op == IR_OP_BIT_AND: return String("bit_and")
    if op == IR_OP_BIT_OR: return String("bit_or")
    if op == IR_OP_BIT_XOR: return String("bit_xor")
    if op == IR_OP_SHL: return String("shl")
    if op == IR_OP_SHR: return String("shr")
    if op == IR_OP_SAR: return String("sar")
    if op == IR_OP_UMIN: return String("umin")
    if op == IR_OP_UMAX: return String("umax")
    if op == IR_OP_U_TO_F: return String("u_to_f")
    if op == IR_OP_S_TO_F: return String("s_to_f")
    if op == IR_OP_F_TO_U: return String("f_to_u")
    if op == IR_OP_BITCAST_F32: return String("bitcast_f32")
    if op == IR_OP_BITCAST_U32: return String("bitcast_u32")
    if op == IR_OP_PACK_F16X2: return String("pack_f16x2")
    if op == IR_OP_UNPACK_F16X2: return String("unpack_f16x2")
    if op == IR_OP_IEQ: return String("ieq")
    if op == IR_OP_INE: return String("ine")
    if op == IR_OP_ULT: return String("ult")
    if op == IR_OP_UGE: return String("uge")
    if op == IR_OP_FLT: return String("flt")
    if op == IR_OP_FGT: return String("fgt")
    if op == IR_OP_FGE: return String("fge")
    if op == IR_OP_FLE: return String("fle")
    if op == IR_OP_LOGICAL_AND: return String("and")
    if op == IR_OP_LOGICAL_OR: return String("or")
    if op == IR_OP_LOGICAL_NOT: return String("not")
    if op == IR_OP_SELECT_F32: return String("select_f32")
    if op == IR_OP_SELECT_U32: return String("select_u32")
    if op == IR_OP_CONSTRUCT_VEC2: return String("vec2")
    if op == IR_OP_CONSTRUCT_VEC3: return String("vec3")
    if op == IR_OP_CONSTRUCT_VEC4: return String("vec4")
    if op == IR_OP_CONSTRUCT_UVEC2: return String("uvec2")
    if op == IR_OP_EXTRACT: return String("extract")
    if op == IR_OP_SAMPLE_LOD: return String("sample_lod")
    if op == IR_OP_SAMPLE_GRAD: return String("sample_grad")
    if op == IR_OP_IF_BEGIN: return String("if_begin")
    if op == IR_OP_ELSE: return String("else")
    if op == IR_OP_IF_END: return String("if_end")
    if op == IR_OP_LOOP_BEGIN: return String("loop_begin")
    if op == IR_OP_BREAK_IF: return String("break_if")
    if op == IR_OP_CONTINUE_IF: return String("continue_if")
    if op == IR_OP_LOOP_END: return String("loop_end")
    if op == IR_OP_RETURN_IF: return String("return_if")
    if op == IR_OP_RAY_QUERY: return String("ray_query")
    if op == IR_OP_BUFFER_OP: return String("buffer_op")
    if op == IR_OP_STORAGE_LOAD_U32: return String("storage_load_u32")
    if op == IR_OP_STORAGE_LOAD_F32: return String("storage_load_f32")
    if op == IR_OP_STORAGE_STORE_U32: return String("storage_store_u32")
    if op == IR_OP_STORAGE_STORE_F32: return String("storage_store_f32")
    if op == IR_OP_LDS_LOAD_U32: return String("lds_load_u32")
    if op == IR_OP_LDS_LOAD_F32: return String("lds_load_f32")
    if op == IR_OP_LDS_STORE_U32: return String("lds_store_u32")
    if op == IR_OP_LDS_STORE_F32: return String("lds_store_f32")
    if op == IR_OP_WORKGROUP_BARRIER: return String("workgroup_barrier")
    if op == IR_OP_GLOBAL_ID_X: return String("global_id_x")
    if op == IR_OP_GLOBAL_ID_Y: return String("global_id_y")
    if op == IR_OP_GLOBAL_ID_Z: return String("global_id_z")
    if op == IR_OP_LOCAL_ID_X: return String("local_id_x")
    if op == IR_OP_LOCAL_ID_Y: return String("local_id_y")
    if op == IR_OP_WORKGROUP_ID_X: return String("workgroup_id_x")
    if op == IR_OP_PUSH_U32: return String("push_u32")
    if op == IR_OP_PUSH_F32: return String("push_f32")
    if op == IR_OP_ATOMIC_ADD_U32: return String("atomic_add_u32")
    if op == IR_OP_CONST_I32: return String("const_i32")
    if op == IR_OP_SADD: return String("sadd")
    if op == IR_OP_SSUB: return String("ssub")
    if op == IR_OP_SMUL: return String("smul")
    if op == IR_OP_SLT: return String("slt")
    if op == IR_OP_SGE: return String("sge")
    if op == IR_OP_F_TO_S: return String("f_to_s")
    if op == IR_OP_VEC_DOT: return String("vec_dot")
    if op == IR_OP_VEC_CROSS: return String("vec_cross")
    if op == IR_OP_SUBGROUP_ADD_F32: return String("subgroup_add_f32")
    if op == IR_OP_SUBGROUP_ADD_U32: return String("subgroup_add_u32")
    if op == IR_OP_SUBGROUP_BALLOT: return String("subgroup_ballot")
    if op == IR_OP_SUBGROUP_ELECT: return String("subgroup_elect")
    if op == IR_OP_STAGE_INPUT: return String("stage_input")
    if op == IR_OP_STAGE_OUTPUT: return String("stage_output")
    if op == IR_OP_SPEC_CONST_BOOL: return String("spec_const_bool")
    if op == IR_OP_SPEC_CONST_U32: return String("spec_const_u32")
    if op == IR_OP_MEMORY_BARRIER: return String("memory_barrier")
    return String("nop")


@fieldwise_init
struct IrBufferBinding(Copyable, Movable):
    """Typed storage or uniform buffer binding descriptor in `ShaderIrGraph` v2."""
    var binding: Int
    var name: String
    var elem_type: Int
    var read_only: Bool
    var is_uniform: Bool


@fieldwise_init
struct IrLdsDecl(Copyable, Movable):
    """Workgroup shared memory (LDS) array declaration in `ShaderIrGraph` v2."""
    var id: UInt32
    var name: String
    var elem_type: Int
    var count: Int


@fieldwise_init
struct IrStageMeta(Copyable, ImplicitlyCopyable, Movable):
    """Target-agnostic stage & workgroup metadata in `ShaderIrGraph` v2."""
    var stage_kind: Int
    var workgroup_x: Int
    var workgroup_y: Int
    var workgroup_z: Int
    var shading_model: Int

    def __init__(out self):
        self.stage_kind = IR_STAGE_SURFACE
        self.workgroup_x = 8
        self.workgroup_y = 8
        self.workgroup_z = 1
        self.shading_model = 0


struct IrImageDecl(Copyable, Movable):
    """Typed 2D storage-image binding (`rgba16f` / `rgba32f`) in `ShaderIrGraph` v2."""
    var binding: Int
    var name: String
    var format_code: UInt32
    var read_only: Bool

    def __init__(out self, binding: Int = 0, name: String = "img0", format_code: UInt32 = IMAGE_FORMAT_RGBA16F, read_only: Bool = False):
        self.binding = binding
        self.name = name
        self.format_code = format_code
        self.read_only = read_only


@fieldwise_init
struct IrOptStats(Copyable, ImplicitlyCopyable, Movable):
    """Counters from `ShaderIrGraph.optimize_ir()` (constant folding, mem2reg, dominator CSE, DCE)."""
    var const_folded: Int
    var mem2reg_promoted: Int
    var cse_eliminated: Int
    var dce_removed: Int
    var dead_inputs_removed: Int
    var dead_params_removed: Int

    def __init__(out self):
        self.const_folded = 0
        self.mem2reg_promoted = 0
        self.cse_eliminated = 0
        self.dce_removed = 0
        self.dead_inputs_removed = 0
        self.dead_params_removed = 0


struct IrBlock(Copyable, Movable):
    """Structured basic block grouping sequential SSA `IrNode` instructions in `ShaderIrGraph` v2."""
    var block_id: Int
    var label: String
    var inst_start: Int
    var inst_end: Int
    var depth: Int

    def __init__(out self, block_id: Int = 0, label: String = "entry", inst_start: Int = 0, inst_end: Int = 0, depth: Int = 0):
        self.block_id = block_id
        self.label = label
        self.inst_start = inst_start
        self.inst_end = inst_end
        self.depth = depth


@fieldwise_init
struct ShaderIrInput(Copyable, Movable):
    var id: UInt32
    var name: String
    var type_kind: Int
    var param_slot: Int


@fieldwise_init
struct ShaderIrOutput(Copyable, Movable):
    var name: String
    var id: UInt32
    var type_kind: Int


@fieldwise_init
struct ShaderIrInst(Copyable, Movable):
    var op: Int
    var result_id: UInt32
    var result_type: Int
    var a: UInt32
    var b: UInt32
    var c: UInt32
    var d: UInt32
    var const_u32: UInt32
    var const_f32: Float32
    var label: String

    @staticmethod
    def make(
        op: Int,
        result_id: UInt32 = 0,
        result_type: Int = IR_TYPE_VOID,
        a: UInt32 = 0,
        b: UInt32 = 0,
        c: UInt32 = 0,
        d: UInt32 = 0,
        const_u32: UInt32 = 0,
        const_f32: Float32 = 0.0,
        label: String = "",
    ) -> Self:
        return Self(op, result_id, result_type, a, b, c, d, const_u32, const_f32, label)


comptime IrNode = ShaderIrInst


def _ir_op_is_side_effect(op: Int) -> Bool:
    return (
        op == IR_OP_STORE_VAR
        or op == IR_OP_IF_BEGIN
        or op == IR_OP_ELSE
        or op == IR_OP_IF_END
        or op == IR_OP_LOOP_BEGIN
        or op == IR_OP_BREAK_IF
        or op == IR_OP_CONTINUE_IF
        or op == IR_OP_LOOP_END
        or op == IR_OP_RETURN_IF
        or op == IR_OP_RAY_QUERY
        or op == IR_OP_BUFFER_OP
        or op == IR_OP_STORAGE_STORE_U32
        or op == IR_OP_STORAGE_STORE_F32
        or op == IR_OP_LDS_STORE_U32
        or op == IR_OP_LDS_STORE_F32
        or op == IR_OP_WORKGROUP_BARRIER
        or op == IR_OP_MEMORY_BARRIER
        or op == IR_OP_ATOMIC_ADD_U32
        or op == IR_OP_SUBGROUP_ADD_F32
        or op == IR_OP_SUBGROUP_ADD_U32
        or op == IR_OP_SUBGROUP_BALLOT
        or op == IR_OP_SUBGROUP_ELECT
        or op == IR_OP_STAGE_OUTPUT
        or op == IR_OP_IMAGE_STORE_RGBA
    )


def _ir_op_is_pure_cse(op: Int) -> Bool:
    if (
        op == IR_OP_FNEG or op == IR_OP_FADD or op == IR_OP_FSUB or op == IR_OP_FMUL or op == IR_OP_FDIV
        or op == IR_OP_FMA or op == IR_OP_FABS or op == IR_OP_FLOOR or op == IR_OP_FRACT
        or op == IR_OP_SIN or op == IR_OP_COS or op == IR_OP_ATAN2 or op == IR_OP_POW
        or op == IR_OP_EXP2 or op == IR_OP_LOG2 or op == IR_OP_SQRT or op == IR_OP_RSQRT
        or op == IR_OP_FMIN or op == IR_OP_FMAX or op == IR_OP_FCLAMP
        or op == IR_OP_IADD or op == IR_OP_ISUB or op == IR_OP_IMUL or op == IR_OP_UDIV or op == IR_OP_UMOD
        or op == IR_OP_SADD or op == IR_OP_SSUB or op == IR_OP_SMUL or op == IR_OP_SLT or op == IR_OP_SGE
        or op == IR_OP_BIT_AND or op == IR_OP_BIT_OR or op == IR_OP_BIT_XOR
        or op == IR_OP_SHL or op == IR_OP_SHR or op == IR_OP_SAR
        or op == IR_OP_UMIN or op == IR_OP_UMAX
        or op == IR_OP_U_TO_F or op == IR_OP_S_TO_F or op == IR_OP_F_TO_U or op == IR_OP_F_TO_S
        or op == IR_OP_BITCAST_F32 or op == IR_OP_BITCAST_U32
        or op == IR_OP_PACK_F16X2 or op == IR_OP_UNPACK_F16X2
        or op == IR_OP_IEQ or op == IR_OP_INE or op == IR_OP_ULT or op == IR_OP_UGE
        or op == IR_OP_FLT or op == IR_OP_FGT or op == IR_OP_FGE or op == IR_OP_FLE
        or op == IR_OP_LOGICAL_AND or op == IR_OP_LOGICAL_OR or op == IR_OP_LOGICAL_NOT
        or op == IR_OP_SELECT_F32 or op == IR_OP_SELECT_U32
        or op == IR_OP_CONSTRUCT_VEC2 or op == IR_OP_CONSTRUCT_VEC3
        or op == IR_OP_CONSTRUCT_VEC4 or op == IR_OP_CONSTRUCT_UVEC2
        or op == IR_OP_EXTRACT or op == IR_OP_VEC_DOT or op == IR_OP_VEC_CROSS
        or op == IR_OP_MAT4_CONSTRUCT or op == IR_OP_MAT4_MUL_VEC4 or op == IR_OP_MAT4_MUL_MAT4
    ):
        return True
    return False


struct _IrIdMap[T: ImplicitlyCopyable & Deinitable](Movable):
    """Fast lookup for densely numbered SSA values with a fallback for sparse IDs.

    Size the array by instruction count, never by the largest untrusted ID.
    Missing entries must stay distinct from valid zero and false values.
    """
    var dense: List[Optional[Self.T]]
    var sparse: Dict[Int, Self.T]

    def __init__(out self, instructions: Int):
        self.dense = List[Optional[Self.T]](length=instructions + 1, fill=None)
        self.sparse = Dict[Int, Self.T]()

    @always_inline
    def get(self, key: Int) -> Optional[Self.T]:
        if key >= 0 and key < len(self.dense):
            return self.dense[key].copy()
        return self.sparse.get(key)

    @always_inline
    def __getitem__(self, key: Int) -> Self.T:
        return self.get(key).value()

    @always_inline
    def __setitem__(mut self, key: Int, value: Self.T):
        if key >= 0 and key < len(self.dense):
            self.dense[key] = value
        else:
            self.sparse[key] = value


struct ShaderIrGraph(Copyable, Movable):
    """Structured SSA intermediate representation (`ShaderIrGraph` v2) with typed bindings,
    storage images, workgroup LDS, `IrBlock` structure, and mem2reg / dominator CSE / DCE passes."""
    var name: String
    var inputs: List[ShaderIrInput]
    var outputs: List[ShaderIrOutput]
    var insts: List[ShaderIrInst]
    var params: ShaderParamBlock
    var uses_texture: Bool
    var uses_sample_grad: Bool
    var uses_wpo: Bool
    var is_portable: Bool
    var direct_authored: Bool
    var non_portable_reason: String
    var stage_meta: IrStageMeta
    var buffers: List[IrBufferBinding]
    var images: List[IrImageDecl]
    var lds_arrays: List[IrLdsDecl]
    var blocks: List[IrBlock]
    var push_word_count: Int
    var bindless_binding: Int
    var bindless_array_len: Int
    var opt_stats: IrOptStats

    def __init__(out self, name: String = "shader"):
        self.name = name
        self.inputs = List[ShaderIrInput]()
        self.outputs = List[ShaderIrOutput]()
        self.insts = List[ShaderIrInst]()
        self.params = ShaderParamBlock()
        self.uses_texture = False
        self.uses_sample_grad = False
        self.uses_wpo = False
        self.is_portable = True
        self.direct_authored = False
        self.non_portable_reason = String("")
        self.stage_meta = IrStageMeta()
        self.buffers = List[IrBufferBinding]()
        self.images = List[IrImageDecl]()
        self.lds_arrays = List[IrLdsDecl]()
        self.blocks = List[IrBlock]()
        self.push_word_count = 0
        self.bindless_binding = 0
        self.bindless_array_len = Int(BINDLESS_MAX_SLOTS)
        self.opt_stats = IrOptStats()

    def rebuild_blocks(mut self):
        """Partitions `self.insts` into structured `IrBlock` ranges across control-flow boundaries."""
        self.blocks.clear()
        var n = len(self.insts)
        if n == 0:
            return
        var cur_start = 0
        var depth = 0
        var bid = 0
        for i in range(n):
            var op = self.insts[i].op
            if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_BEGIN or op == IR_OP_LOOP_END:
                if i > cur_start:
                    self.blocks.append(IrBlock(bid, "bb" + String(bid), cur_start, i, depth))
                    bid += 1
                if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
                    depth = max(0, depth - 1)
                var lbl = "if" if op == IR_OP_IF_BEGIN else (
                    "else" if op == IR_OP_ELSE else (
                        "loop" if op == IR_OP_LOOP_BEGIN else "merge"
                    )
                )
                self.blocks.append(IrBlock(bid, lbl + "_" + String(bid), i, i + 1, depth))
                bid += 1
                if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
                    depth += 1
                cur_start = i + 1
        if cur_start < n:
            self.blocks.append(IrBlock(bid, "bb" + String(bid), cur_start, n, depth))

    def _remap_id(self, remap: Dict[Int, UInt32], id: UInt32) -> UInt32:
        if id == 0:
            return 0
        var cur = id
        for _ in range(16):
            var found = remap.get(Int(cur))
            if not found or found.value() == cur:
                break
            cur = found.value()
        return cur

    def _apply_remap(mut self, remap: Dict[Int, UInt32]):
        if len(remap) == 0:
            return
        for i in range(len(self.insts)):
            if self.insts[i].a != 0:
                self.insts[i].a = self._remap_id(remap, self.insts[i].a)
            if self.insts[i].b != 0:
                self.insts[i].b = self._remap_id(remap, self.insts[i].b)
            if self.insts[i].c != 0:
                self.insts[i].c = self._remap_id(remap, self.insts[i].c)
            if self.insts[i].d != 0:
                self.insts[i].d = self._remap_id(remap, self.insts[i].d)
        for i in range(len(self.outputs)):
            if self.outputs[i].id != 0:
                self.outputs[i].id = self._remap_id(remap, self.outputs[i].id)

    def run_const_fold(mut self) -> Int:
        """Constant-folding & algebraic identity pass over pure SSA instructions."""
        var f_consts = _IrIdMap[Float32](len(self.insts))
        var u_consts = _IrIdMap[UInt32](len(self.insts))
        var i_consts = _IrIdMap[Int32](len(self.insts))
        var b_consts = _IrIdMap[UInt32](len(self.insts))
        var remap = Dict[Int, UInt32]()
        var folded = 0

        for i in range(len(self.insts)):
            ref ins = self.insts[i]
            var op = ins.op
            if op == IR_OP_CONST_F32 and ins.result_id != 0:
                f_consts[Int(ins.result_id)] = ins.const_f32
                continue
            if op == IR_OP_CONST_U32 and ins.result_id != 0:
                u_consts[Int(ins.result_id)] = ins.const_u32
                continue
            if op == IR_OP_CONST_I32 and ins.result_id != 0:
                i_consts[Int(ins.result_id)] = bitcast[DType.int32](ins.const_u32)
                continue
            if op == IR_OP_CONST_BOOL and ins.result_id != 0:
                b_consts[Int(ins.result_id)] = ins.const_u32
                continue

            var a = self._remap_id(remap, ins.a)
            var b = self._remap_id(remap, ins.b)
            var c = self._remap_id(remap, ins.c)
            ins.a = a
            ins.b = b
            ins.c = c
            if ins.d != 0:
                ins.d = self._remap_id(remap, ins.d)

            if ins.result_id == 0:
                continue

            var fa = f_consts.get(Int(a))
            var fb = f_consts.get(Int(b))
            var fc = f_consts.get(Int(c))
            var ua = u_consts.get(Int(a))
            var ub = u_consts.get(Int(b))
            var ia = i_consts.get(Int(a))
            var ib = i_consts.get(Int(b))
            var ba = b_consts.get(Int(a))
            var bb = b_consts.get(Int(b))

            var did_f = False
            var out_f = Float32(0.0)
            var did_u = False
            var out_u = UInt32(0)
            var did_i = False
            var out_i = Int32(0)
            var did_b = False
            var out_b = UInt32(0)

            if op == IR_OP_FNEG and fa:
                out_f = -fa.value()
                did_f = True
            elif op == IR_OP_FABS and fa:
                var v = fa.value()
                out_f = -v if v < Float32(0.0) else v
                did_f = True
            elif op == IR_OP_FLOOR and fa:
                out_f = floor(fa.value())
                did_f = True
            elif op == IR_OP_FADD:
                if fa and fb:
                    out_f = fa.value() + fb.value()
                    did_f = True
                elif fb and fb.value() == Float32(0.0):
                    remap[Int(ins.result_id)] = a
                    folded += 1
                    continue
                elif fa and fa.value() == Float32(0.0):
                    remap[Int(ins.result_id)] = b
                    folded += 1
                    continue
            elif op == IR_OP_FSUB:
                if fa and fb:
                    out_f = fa.value() - fb.value()
                    did_f = True
                elif fb and fb.value() == Float32(0.0):
                    remap[Int(ins.result_id)] = a
                    folded += 1
                    continue
            elif op == IR_OP_FMUL:
                if fa and fb:
                    out_f = fa.value() * fb.value()
                    did_f = True
                elif fb and fb.value() == Float32(1.0):
                    remap[Int(ins.result_id)] = a
                    folded += 1
                    continue
                elif fa and fa.value() == Float32(1.0):
                    remap[Int(ins.result_id)] = b
                    folded += 1
                    continue
                elif (fb and fb.value() == Float32(0.0)) or (fa and fa.value() == Float32(0.0)):
                    out_f = Float32(0.0)
                    did_f = True
            elif op == IR_OP_FDIV and fa and fb and fb.value() != Float32(0.0):
                out_f = fa.value() / fb.value()
                did_f = True
            elif op == IR_OP_FMA and fa and fb and fc:
                out_f = fa.value() * fb.value() + fc.value()
                did_f = True
            elif op == IR_OP_FMIN and fa and fb:
                out_f = min(fa.value(), fb.value())
                did_f = True
            elif op == IR_OP_FMAX and fa and fb:
                out_f = max(fa.value(), fb.value())
                did_f = True
            elif op == IR_OP_FCLAMP and fa and fb and fc:
                out_f = max(fb.value(), min(fc.value(), fa.value()))
                did_f = True
            elif op == IR_OP_IADD and ua and ub:
                out_u = ua.value() + ub.value()
                did_u = True
            elif op == IR_OP_ISUB and ua and ub:
                out_u = ua.value() - ub.value()
                did_u = True
            elif op == IR_OP_IMUL and ua and ub:
                out_u = ua.value() * ub.value()
                did_u = True
            elif op == IR_OP_BIT_AND and ua and ub:
                out_u = ua.value() & ub.value()
                did_u = True
            elif op == IR_OP_BIT_OR and ua and ub:
                out_u = ua.value() | ub.value()
                did_u = True
            elif op == IR_OP_BIT_XOR and ua and ub:
                out_u = ua.value() ^ ub.value()
                did_u = True
            elif op == IR_OP_SHL and ua and ub:
                out_u = ua.value() << (ub.value() & UInt32(31))
                did_u = True
            elif op == IR_OP_SHR and ua and ub:
                out_u = ua.value() >> (ub.value() & UInt32(31))
                did_u = True
            elif op == IR_OP_IEQ and ua and ub:
                out_b = UInt32(1) if ua.value() == ub.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_INE and ua and ub:
                out_b = UInt32(1) if ua.value() != ub.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_FLT and fa and fb:
                out_b = UInt32(1) if fa.value() < fb.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_FGT and fa and fb:
                out_b = UInt32(1) if fa.value() > fb.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_FGE and fa and fb:
                out_b = UInt32(1) if fa.value() >= fb.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_FLE and fa and fb:
                out_b = UInt32(1) if fa.value() <= fb.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_LOGICAL_AND and ba and bb:
                out_b = UInt32(1) if (ba.value() != 0 and bb.value() != 0) else UInt32(0)
                did_b = True
            elif op == IR_OP_LOGICAL_OR and ba and bb:
                out_b = UInt32(1) if (ba.value() != 0 or bb.value() != 0) else UInt32(0)
                did_b = True
            elif op == IR_OP_LOGICAL_NOT and ba:
                out_b = UInt32(1) if ba.value() == 0 else UInt32(0)
                did_b = True
            elif op == IR_OP_SELECT_F32 and ba:
                remap[Int(ins.result_id)] = b if ba.value() != 0 else c
                folded += 1
                continue
            elif op == IR_OP_SELECT_U32 and ba:
                remap[Int(ins.result_id)] = b if ba.value() != 0 else c
                folded += 1
                continue
            elif op == IR_OP_SADD and ia and ib:
                out_i = ia.value() + ib.value()
                did_i = True
            elif op == IR_OP_SSUB and ia and ib:
                out_i = ia.value() - ib.value()
                did_i = True
            elif op == IR_OP_SMUL and ia and ib:
                out_i = ia.value() * ib.value()
                did_i = True
            elif op == IR_OP_SLT and ia and ib:
                out_b = UInt32(1) if ia.value() < ib.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_SGE and ia and ib:
                out_b = UInt32(1) if ia.value() >= ib.value() else UInt32(0)
                did_b = True
            elif op == IR_OP_UMIN and ua and ub:
                out_u = ua.value() if ua.value() < ub.value() else ub.value()
                did_u = True
            elif op == IR_OP_UMAX and ua and ub:
                out_u = ua.value() if ua.value() > ub.value() else ub.value()
                did_u = True

            if did_f and isfinite(out_f):
                ins.op = IR_OP_CONST_F32
                ins.result_type = IR_TYPE_F32
                ins.a = 0
                ins.b = 0
                ins.c = 0
                ins.d = 0
                ins.const_f32 = out_f
                ins.const_u32 = bitcast[DType.uint32](out_f)
                f_consts[Int(ins.result_id)] = out_f
                folded += 1
            elif did_u:
                ins.op = IR_OP_CONST_U32
                ins.result_type = IR_TYPE_U32
                ins.a = 0
                ins.b = 0
                ins.c = 0
                ins.d = 0
                ins.const_u32 = out_u
                ins.const_f32 = Float32(0.0)
                u_consts[Int(ins.result_id)] = out_u
                folded += 1
            elif did_i:
                ins.op = IR_OP_CONST_I32
                ins.result_type = IR_TYPE_I32
                ins.a = 0
                ins.b = 0
                ins.c = 0
                ins.d = 0
                ins.const_u32 = bitcast[DType.uint32](out_i)
                ins.const_f32 = Float32(0.0)
                i_consts[Int(ins.result_id)] = out_i
                folded += 1
            elif did_b:
                ins.op = IR_OP_CONST_BOOL
                ins.result_type = IR_TYPE_BOOL
                ins.a = 0
                ins.b = 0
                ins.c = 0
                ins.d = 0
                ins.const_u32 = out_b
                ins.const_f32 = Float32(0.0)
                b_consts[Int(ins.result_id)] = out_b
                folded += 1

        self._apply_remap(remap)
        self.opt_stats.const_folded += folded
        return folded

    def run_mem2reg(mut self) -> Int:
        """Promotes non-loop local `IR_OP_VAR_F32`/`IR_OP_VAR_U32` load/store sequences to pure SSA values."""
        var n = len(self.insts)
        if n == 0:
            return 0
        # Identify variables written inside any control-flow block (if/else/loop); keep those in memory.
        var var_ids = Dict[Int, Bool]()
        var var_in_cf = Dict[Int, Bool]()
        var depth = 0
        for i in range(n):
            var op = self.insts[i].op
            if op == IR_OP_VAR_F32 or op == IR_OP_VAR_U32:
                var_ids[Int(self.insts[i].result_id)] = True
            elif op == IR_OP_IF_BEGIN or op == IR_OP_LOOP_BEGIN:
                depth += 1
            elif op == IR_OP_IF_END or op == IR_OP_LOOP_END:
                depth = max(0, depth - 1)
            elif op == IR_OP_STORE_VAR:
                if depth > 0:
                    var_in_cf[Int(self.insts[i].a)] = True

        var cur_val = Dict[Int, UInt32]()
        var remap = Dict[Int, UInt32]()
        var promoted = 0
        var still_loaded = Dict[Int, Bool]()
        depth = 0

        for i in range(n):
            ref ins = self.insts[i]
            var op = ins.op
            if op == IR_OP_IF_BEGIN or op == IR_OP_LOOP_BEGIN:
                depth += 1
                continue
            elif op == IR_OP_IF_END or op == IR_OP_LOOP_END:
                depth = max(0, depth - 1)
                continue
            if ins.a != 0:
                ins.a = self._remap_id(remap, ins.a)
            if ins.b != 0:
                ins.b = self._remap_id(remap, ins.b)
            if ins.c != 0:
                ins.c = self._remap_id(remap, ins.c)
            if ins.d != 0:
                ins.d = self._remap_id(remap, ins.d)

            if op == IR_OP_STORE_VAR:
                var vid = Int(ins.a)
                if (vid in var_ids) and not (vid in var_in_cf) and depth == 0:
                    cur_val[vid] = ins.b
                    ins.op = IR_OP_NOP
                    ins.a = 0
                    ins.b = 0
                    promoted += 1
            elif op == IR_OP_LOAD_VAR:
                var vid = Int(ins.a)
                if (vid in var_ids) and not (vid in var_in_cf):
                    var val = cur_val.get(vid)
                    if val:
                        remap[Int(ins.result_id)] = val.value()
                        ins.op = IR_OP_NOP
                        ins.result_id = 0
                        ins.a = 0
                        promoted += 1
                    else:
                        still_loaded[vid] = True
                else:
                    still_loaded[vid] = True

        # Clean up dead var declarations that were fully promoted
        for i in range(n):
            var op = self.insts[i].op
            if op == IR_OP_VAR_F32 or op == IR_OP_VAR_U32:
                var vid = Int(self.insts[i].result_id)
                if not (vid in var_in_cf) and not (vid in still_loaded) and (vid in cur_val):
                    self.insts[i].op = IR_OP_NOP
                    self.insts[i].result_id = 0

        self._apply_remap(remap)
        self.opt_stats.mem2reg_promoted += promoted
        return promoted

    def run_cse(mut self) -> Int:
        """Dominator-scoped Common Subexpression Elimination across structured control flow."""
        comptime ExprKey = Tuple[Int, Int, UInt32, UInt32, UInt32, UInt32, UInt32]
        var scope_stack = List[Dict[ExprKey, UInt32]]()
        scope_stack.append(Dict[ExprKey, UInt32]())
        var remap = Dict[Int, UInt32]()
        var eliminated = 0

        for i in range(len(self.insts)):
            ref ins = self.insts[i]
            var op = ins.op
            if op == IR_OP_IF_BEGIN or op == IR_OP_LOOP_BEGIN:
                if ins.a != 0:
                    ins.a = self._remap_id(remap, ins.a)
                scope_stack.append(Dict[ExprKey, UInt32]())
                continue
            elif op == IR_OP_ELSE:
                if len(scope_stack) > 1:
                    _ = scope_stack.pop()
                scope_stack.append(Dict[ExprKey, UInt32]())
                continue
            elif op == IR_OP_IF_END or op == IR_OP_LOOP_END:
                if len(scope_stack) > 1:
                    _ = scope_stack.pop()
                continue
            elif op == IR_OP_WORKGROUP_BARRIER:
                # Barrier fences memory; pure SSA expressions remain valid, so keep dominating scopes intact.
                continue

            if ins.a != 0:
                ins.a = self._remap_id(remap, ins.a)
            if ins.b != 0:
                ins.b = self._remap_id(remap, ins.b)
            if ins.c != 0:
                ins.c = self._remap_id(remap, ins.c)
            if ins.d != 0:
                ins.d = self._remap_id(remap, ins.d)

            if ins.result_id == 0:
                continue
            if _ir_op_is_pure_cse(op):
                var a = ins.a
                var b = ins.b
                # Canonicalize commutative ops so (a + b) == (b + a)
                if (
                    op == IR_OP_FADD or op == IR_OP_FMUL or op == IR_OP_FMIN or op == IR_OP_FMAX
                    or op == IR_OP_IADD or op == IR_OP_IMUL or op == IR_OP_BIT_AND or op == IR_OP_BIT_OR
                    or op == IR_OP_BIT_XOR or op == IR_OP_IEQ or op == IR_OP_INE
                    or op == IR_OP_LOGICAL_AND or op == IR_OP_LOGICAL_OR
                    or op == IR_OP_SADD or op == IR_OP_SMUL or op == IR_OP_VEC_DOT
                ):
                    if b < a:
                        var t = a
                        a = b
                        b = t
                var key = (op, ins.result_type, a, b, ins.c, ins.d, ins.const_u32)
                # Search dominating ancestor scopes from innermost to outermost
                var found_id = UInt32(0)
                for si in range(len(scope_stack) - 1, -1, -1):
                    var prev = scope_stack[si].get(key)
                    if prev:
                        found_id = prev.value()
                        break
                if found_id != 0:
                    remap[Int(ins.result_id)] = found_id
                    ins.op = IR_OP_NOP
                    ins.result_id = 0
                    eliminated += 1
                else:
                    var top = len(scope_stack) - 1
                    scope_stack[top][key] = ins.result_id

        self._apply_remap(remap)
        self.opt_stats.cse_eliminated += eliminated
        return eliminated

    def run_dce(mut self) -> Int:
        """Dead Code Elimination pruning unused SSA instructions, dead inputs, and dead param slots."""
        var n = len(self.insts)
        if n == 0:
            return 0
        var live_ids = _IrIdMap[Bool](n)
        var live_inst = List[Bool](length=n, fill=False)

        for i in range(len(self.outputs)):
            if self.outputs[i].id != 0:
                live_ids[Int(self.outputs[i].id)] = True

        # Side-effecting ops & control-flow skeleton are always live roots
        for i in range(n):
            var op = self.insts[i].op
            if _ir_op_is_side_effect(op):
                live_inst[i] = True
                if self.insts[i].a != 0:
                    live_ids[Int(self.insts[i].a)] = True
                if self.insts[i].b != 0:
                    live_ids[Int(self.insts[i].b)] = True
                if self.insts[i].c != 0:
                    live_ids[Int(self.insts[i].c)] = True
                if self.insts[i].d != 0:
                    live_ids[Int(self.insts[i].d)] = True

        # Fixed-point backward liveness propagation (handles loops & local vars)
        var changed = True
        var iters = 0
        while changed and iters < 32:
            changed = False
            iters += 1
            for i in range(n - 1, -1, -1):
                if live_inst[i]:
                    continue
                ref ins = self.insts[i]
                if ins.op == IR_OP_NOP:
                    continue
                if ins.result_id != 0 and live_ids.get(Int(ins.result_id)):
                    live_inst[i] = True
                    changed = True
                    if ins.a != 0 and not live_ids.get(Int(ins.a)):
                        live_ids[Int(ins.a)] = True
                    if ins.b != 0 and not live_ids.get(Int(ins.b)):
                        live_ids[Int(ins.b)] = True
                    if ins.c != 0 and not live_ids.get(Int(ins.c)):
                        live_ids[Int(ins.c)] = True
                    if ins.d != 0 and not live_ids.get(Int(ins.d)):
                        live_ids[Int(ins.d)] = True

        var new_insts = List[ShaderIrInst](capacity=n)
        var removed = 0
        var dead_inputs = 0
        var dead_params = 0
        for i in range(n):
            if live_inst[i]:
                new_insts.append(self.insts[i].copy())
            else:
                removed += 1
                if self.insts[i].op == IR_OP_INPUT:
                    dead_inputs += 1
                elif self.insts[i].op == IR_OP_PARAM_F32:
                    dead_params += 1
        self.insts = new_insts^

        # Prune dead entries from `self.inputs` as well so `len(ir.inputs)` reflects live inputs
        var new_inputs = List[ShaderIrInput](capacity=len(self.inputs))
        for i in range(len(self.inputs)):
            if live_ids.get(Int(self.inputs[i].id)):
                new_inputs.append(self.inputs[i].copy())
        self.inputs = new_inputs^

        self.opt_stats.dce_removed += removed
        self.opt_stats.dead_inputs_removed += dead_inputs
        self.opt_stats.dead_params_removed += dead_params
        return removed

    def optimize_ir(mut self) -> IrOptStats:
        """Runs mem2reg -> constant folding -> dominator-scoped CSE -> DCE -> structured `IrBlock` rebuild."""
        _ = self.run_mem2reg()
        _ = self.run_const_fold()
        _ = self.run_cse()
        _ = self.run_dce()
        self.rebuild_blocks()
        return self.opt_stats

    def validate(self) -> IrValidationResult:
        """Validates SSA def-before-use, type compatibility, binding declarations, and CFG nesting."""
        return validate_ir(self)

    def slice_wpo(self) -> ShaderIrGraph:
        """Produces a dead-output-sliced IR graph containing only `world_pos_offset.{x,y,z}` live ops."""
        var sliced = self.copy()
        sliced.stage_meta.stage_kind = IR_STAGE_VERTEX
        var keep = List[ShaderIrOutput]()
        for i in range(len(self.outputs)):
            ref o = self.outputs[i]
            if (
                o.name == "world_pos_offset.x"
                or o.name == "world_pos_offset.y"
                or o.name == "world_pos_offset.z"
            ):
                keep.append(o.copy())
        sliced.outputs = keep^
        _ = sliced.run_dce()
        sliced.rebuild_blocks()
        return sliced^

    def inst_count(self) -> Int:
        return len(self.insts)

    def count_op(self, op: Int) -> Int:
        var n = 0
        for i in range(len(self.insts)):
            if self.insts[i].op == op:
                n += 1
        return n

    def has_op(self, op: Int) -> Bool:
        return self.count_op(op) > 0

    def find_inst(self, result_id: UInt32) -> Int:
        for i in range(len(self.insts)):
            if self.insts[i].result_id == result_id and result_id != 0:
                return i
        return -1

    def dump_text(self) -> String:
        """Pretty-prints the structured SSA IR for debugging, tests, and tooling."""
        var out = String("shader_ir ") + self.name + " {\n"
        for i in range(len(self.inputs)):
            ref inp = self.inputs[i]
            out += "  in %" + String(inp.id) + " : " + ir_type_name(inp.type_kind) + " = " + inp.name
            if inp.param_slot >= 0:
                out += " [param_slot=" + String(inp.param_slot) + "]"
            out += "\n"
        var indent = 1
        for i in range(len(self.insts)):
            ref ins = self.insts[i]
            if ins.op == IR_OP_ELSE or ins.op == IR_OP_IF_END or ins.op == IR_OP_LOOP_END:
                if indent > 1:
                    indent -= 1
            for _ in range(indent):
                out += "  "
            if ins.result_id != 0:
                out += "%" + String(ins.result_id) + " : " + ir_type_name(ins.result_type) + " = "
            out += ir_op_name(ins.op)
            if ins.op == IR_OP_CONST_F32:
                out += " " + String(Float64(ins.const_f32))
            elif ins.op == IR_OP_CONST_U32 or ins.op == IR_OP_CONST_BOOL:
                out += " " + String(ins.const_u32)
            elif ins.op == IR_OP_PARAM_F32 or ins.op == IR_OP_INPUT:
                out += " " + ins.label
            else:
                if ins.a != 0:
                    out += " %" + String(ins.a)
                if ins.b != 0:
                    out += ", %" + String(ins.b)
                if ins.c != 0:
                    out += ", %" + String(ins.c)
                if ins.d != 0:
                    out += ", %" + String(ins.d)
                if ins.op == IR_OP_EXTRACT:
                    out += "[" + String(ins.const_u32) + "]"
            out += "\n"
            if ins.op == IR_OP_IF_BEGIN or ins.op == IR_OP_ELSE or ins.op == IR_OP_LOOP_BEGIN:
                indent += 1
        for i in range(len(self.outputs)):
            ref o = self.outputs[i]
            out += "  out " + o.name + " : " + ir_type_name(o.type_kind) + " = %" + String(o.id) + "\n"
        out += "}\n"
        return out^


# ============================================================================
# 8. Top-Level `ShaderDsl` Builder (Direct `ShaderIrBuilder` / `ShaderIrGraph`)
# ============================================================================

struct ShaderDsl(Movable):
    """High-level Pure-Mojo GPU Shader Builder recording directly into `ShaderIrBuilder`/`ShaderIrGraph`
    with an explicit raw `AaaSpirvModule` escape hatch strictly for ray-query / low-level shaders."""
    var _box: List[_ShaderDslHost]
    var mod_addr: Int
    var _ir_inputs: List[ShaderIrInput]
    var _param_block: ShaderParamBlock
    var _param_mode: Int
    var _param_globals_buf: UInt32
    var _param_shader_slot_id: UInt32
    var _param_live_cond_id: UInt32
    var _bindless_array_var: UInt32

    def __init__(
        out self,
        exec_model: UInt32 = MODEL_GL_COMPUTE,
        group_width: Int = 8,
        group_height: Int = 8,
        push_words: Int = 16,
        enable_bindless: Bool = False,
        enable_ray_query: Bool = False,
        early_depth: Bool = True,
        enable_subgroups: Bool = False,
        enable_storage_image_formats: Bool = False,
        ir_only: Bool = True,
    ):
        self._box = List[_ShaderDslHost](capacity=1)
        self._box.append(
            _ShaderDslHost(
                exec_model=exec_model,
                group_width=group_width,
                group_height=group_height,
                push_words=push_words,
                enable_bindless=enable_bindless,
                enable_ray_query=enable_ray_query,
                early_depth=early_depth,
                enable_subgroups=enable_subgroups,
                enable_storage_image_formats=enable_storage_image_formats,
                ir_only=ir_only,
            )
        )
        self.mod_addr = Int(self._box.unsafe_ptr())
        self._ir_inputs = List[ShaderIrInput]()
        self._param_block = ShaderParamBlock()
        self._param_mode = _PARAM_MODE_CONST
        self._param_globals_buf = 0
        self._param_shader_slot_id = 0
        self._param_live_cond_id = 0
        self._bindless_array_var = 0

    @always_inline
    def raw_spirv_escape(mut self) -> Pointer[AaaSpirvModule, MutAnyOrigin]:
        """Explicit raw `AaaSpirvModule` escape hatch strictly for ray-query / low-level SPIR-V shaders."""
        var h = _mod(self.mod_addr)
        h[].used_raw_escape = True
        if h[].ir.graph.is_portable:
            h[].ir.graph.is_portable = False
            h[].ir.graph.non_portable_reason = String("raw_spirv_escape")
        return Pointer[AaaSpirvModule, MutAnyOrigin](unsafe_from_address=self.mod_addr)

    @always_inline
    def raw_module(mut self) -> Pointer[AaaSpirvModule, MutAnyOrigin]:
        """Explicit raw `AaaSpirvModule` escape hatch strictly for ray-query / low-level SPIR-V shaders."""
        return self.raw_spirv_escape()

    @always_inline
    def spec_constant_bool(mut self, spec_id: Int, default_val: Bool = True) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].spec_constant_bool(spec_id, default_val))

    @always_inline
    def spec_constant_u32(mut self, spec_id: Int, default_val: UInt32 = 0) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].spec_constant_u32(spec_id, default_val))

    @always_inline
    def f32(mut self, val: Float32) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].float(val))

    @always_inline
    def u32(mut self, val: UInt32) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].uint(val))

    @always_inline
    def vec2(mut self, x: GpuF32, y: GpuF32) -> GpuVec2:
        return GpuVec2(x, y)

    @always_inline
    def vec2_const(mut self, x: Float32, y: Float32) -> GpuVec2:
        return GpuVec2(self.f32(x), self.f32(y))

    @always_inline
    def vec3(mut self, x: GpuF32, y: GpuF32, z: GpuF32) -> GpuVec3:
        return GpuVec3(x, y, z)

    @always_inline
    def vec3_const(mut self, x: Float32, y: Float32, z: Float32) -> GpuVec3:
        return GpuVec3(self.f32(x), self.f32(y), self.f32(z))

    @always_inline
    def vec4(mut self, x: GpuF32, y: GpuF32, z: GpuF32, w: GpuF32) -> GpuVec4:
        return GpuVec4(x, y, z, w)

    @always_inline
    def vec4_const(mut self, x: Float32, y: Float32, z: Float32, w: Float32) -> GpuVec4:
        return GpuVec4(self.f32(x), self.f32(y), self.f32(z), self.f32(w))

    @always_inline
    def var_f32(mut self, initial: GpuF32) -> GpuVarF32:
        return GpuVarF32(self.mod_addr, _mod(self.mod_addr)[].fvar(initial.id))

    @always_inline
    def var_f32_const(mut self, initial: Float32) -> GpuVarF32:
        var init_v = self.f32(initial)
        return GpuVarF32(self.mod_addr, _mod(self.mod_addr)[].fvar(init_v.id))

    @always_inline
    def var_u32(mut self, initial: GpuU32) -> GpuVarU32:
        return GpuVarU32(self.mod_addr, _mod(self.mod_addr)[].uvar(initial.id))

    @always_inline
    def var_vec3(mut self, initial: GpuVec3) -> GpuVarVec3:
        return GpuVarVec3(
            self.var_f32(initial.x()),
            self.var_f32(initial.y()),
            self.var_f32(initial.z()),
        )

    @always_inline
    def buffer[StrideWords: Int = 1](mut self, binding: Int, set: Int = 0) -> BufferRef[StrideWords]:
        return BufferRef[StrideWords](self.mod_addr, _mod(self.mod_addr)[].buffer(binding, set))

    @always_inline
    def sampled_tex2d(mut self, binding: Int, set: Int = 0) -> SampledTex2D:
        var pair = _mod(self.mod_addr)[].sampled_image_2d(binding, set, is_uint=False, is_cube=False)
        return SampledTex2D(self.mod_addr, pair[0], pair[1])

    @always_inline
    def sampled_cube(mut self, binding: Int, set: Int = 0) -> SampledCube:
        var pair = _mod(self.mod_addr)[].sampled_image_2d(binding, set, is_uint=False, is_cube=True)
        return SampledCube(self.mod_addr, pair[0], pair[1])

    @always_inline
    def bindless_tex2d(mut self, binding: Int, array_len: Int, set: Int = 0) -> BindlessTex2D:
        var pair = _mod(self.mod_addr)[].bindless_sampled_array_2d(binding, array_len, set)
        self._bindless_array_var = pair[1]
        return BindlessTex2D(self.mod_addr, pair[0], pair[1])

    def configure_spirv_param_source(
        mut self,
        b_globals: UInt32,
        shader_slot_id: UInt32,
        initial_params: ShaderParamBlock = ShaderParamBlock(),
    ):
        """Routes `param_float` / `param_vec3` / `param_color` reads to `BIND_AAA_GLOBALS` with default fallback."""
        var m = _mod(self.mod_addr)
        var slot_masked = m[].bit_and(shader_slot_id, m[].uint(UInt32(SHADER_PARAM_MAX_SLOTS - 1)))
        var mask_word = m[].load_word(b_globals, m[].uint(UInt32(AAA_GLOBALS_SHADER_PARAMS_MASK_WORD)))
        var slot_bit = m[].shl(m[].uint(1), slot_masked)
        var live_cond = m[].ine(m[].bit_and(mask_word, slot_bit), m[].uint(0))
        self._param_mode = _PARAM_MODE_SPIRV_GLOBALS
        self._param_globals_buf = b_globals
        self._param_shader_slot_id = slot_masked
        self._param_live_cond_id = live_cond
        self._param_block = initial_params.copy()

    def configure_ir_param_capture(mut self, initial_params: ShaderParamBlock = ShaderParamBlock()):
        """Routes `param_float` / `param_vec3` / `param_color` reads to direct `ShaderIrBuilder` `IR_OP_PARAM_F32` nodes."""
        var h = _mod(self.mod_addr)
        if len(h[].ir.graph.insts) == 0 and len(h[].ir_header) == 0 and len(h[].ir_consts) == 0:
            h[].ir_only = True
        h[].ir.graph.stage_meta.stage_kind = IR_STAGE_SURFACE
        self._param_mode = _PARAM_MODE_IR_CAPTURE
        self._param_block = initial_params.copy()

    def _emit_param_slot_f32(mut self, slot: Int, default_val: Float32, name: String) -> GpuF32:
        var m = _mod(self.mod_addr)
        if slot < 0 or slot >= SHADER_PARAM_MAX_FLOATS:
            return GpuF32(self.mod_addr, m[].float(default_val))
        if self._param_mode == _PARAM_MODE_IR_CAPTURE:
            var id = m[].fresh_ir_input(name, IR_TYPE_F32, slot)
            self._ir_inputs.append(ShaderIrInput(id, name, IR_TYPE_F32, slot))
            return GpuF32(self.mod_addr, id)
        if self._param_mode == _PARAM_MODE_SPIRV_GLOBALS:
            var base = m[].iadd(
                m[].uint(UInt32(AAA_GLOBALS_SHADER_PARAMS_WORD)),
                m[].imul(self._param_shader_slot_id, m[].uint(UInt32(SHADER_PARAM_MAX_FLOATS))),
            )
            var live_v = m[].load_float(self._param_globals_buf, m[].iadd(base, m[].uint(UInt32(slot))))
            var def_v = m[].float(default_val)
            return GpuF32(self.mod_addr, m[].select_f(self._param_live_cond_id, live_v, def_v))
        return GpuF32(self.mod_addr, m[].float(default_val))

    def param_float(
        mut self,
        name: String,
        default: Float32 = 0.0,
        min_val: Float32 = 0.0,
        max_val: Float32 = 1.0,
        step: Float32 = 0.0,
    ) -> GpuF32:
        """Declares & reads a typed float parameter in the 16-float `ShaderParamBlock`."""
        var slot = self._param_block.param_float(name, default, min_val, max_val, step)
        var clamped = self._param_block.values[slot] if slot >= 0 else default
        return self._emit_param_slot_f32(slot, clamped, name)

    def param_vec3(
        mut self,
        name: String,
        default: Vec3 = Vec3(0.0, 0.0, 0.0),
        min_val: Float32 = -10.0,
        max_val: Float32 = 10.0,
        step: Float32 = 0.0,
    ) -> GpuVec3:
        """Declares & reads a typed `vec3` parameter (3 contiguous floats) in the 16-float `ShaderParamBlock`."""
        var slot = self._param_block.param_vec3(name, default, min_val, max_val, step)
        var dx = self._param_block.values[slot] if slot >= 0 else default.x
        var dy = self._param_block.values[slot + 1] if slot >= 0 else default.y
        var dz = self._param_block.values[slot + 2] if slot >= 0 else default.z
        var gx = self._emit_param_slot_f32(slot, dx, name + ".x")
        var gy = self._emit_param_slot_f32(slot + 1 if slot >= 0 else -1, dy, name + ".y")
        var gz = self._emit_param_slot_f32(slot + 2 if slot >= 0 else -1, dz, name + ".z")
        return GpuVec3(gx, gy, gz)

    def param_color(
        mut self,
        name: String,
        default_rgb: Vec3 = Vec3(1.0, 1.0, 1.0),
    ) -> GpuVec3:
        """Declares & reads a typed RGB `[0, 1]` color parameter in the 16-float `ShaderParamBlock`."""
        var slot = self._param_block.param_color(name, default_rgb)
        var dr = self._param_block.values[slot] if slot >= 0 else default_rgb.x
        var dg = self._param_block.values[slot + 1] if slot >= 0 else default_rgb.y
        var db = self._param_block.values[slot + 2] if slot >= 0 else default_rgb.z
        var gr = self._emit_param_slot_f32(slot, dr, name + ".r")
        var gg = self._emit_param_slot_f32(slot + 1 if slot >= 0 else -1, dg, name + ".g")
        var gb = self._emit_param_slot_f32(slot + 2 if slot >= 0 else -1, db, name + ".b")
        return GpuVec3(gr, gg, gb)

    # ---- Audio-Reactive Telemetry Accessors (`BIND_AAA_GLOBALS[3816..3831]` / `u_audio[4]`) ----

    def _emit_audio_slot_f32(mut self, slot: Int) -> GpuF32:
        var m = _mod(self.mod_addr)
        var clamped = max(0, min(15, slot))
        if self._param_mode == _PARAM_MODE_IR_CAPTURE:
            var aname = "u_audio_" + String(clamped)
            var id = m[].fresh_ir_input(aname, IR_TYPE_F32, -1)
            self._ir_inputs.append(ShaderIrInput(id, aname, IR_TYPE_F32, -1))
            return GpuF32(self.mod_addr, id)
        if self._param_mode == _PARAM_MODE_SPIRV_GLOBALS and self._param_globals_buf != 0:
            var word_idx = UInt32(AAA_GLOBALS_AUDIO_TELEMETRY_WORD + clamped)
            return GpuF32(self.mod_addr, m[].load_float(self._param_globals_buf, m[].uint(word_idx)))
        return GpuF32(self.mod_addr, m[].float(0.0))

    def audio_bpm_phase(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(0)

    def audio_cycle_phase(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(1)

    def audio_beat_pulse(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(2)

    def audio_bar_index(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(3)

    def audio_kick(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(4)

    def audio_snare(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(5)

    def audio_hat(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(6)

    def audio_rms(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(7)

    def audio_bands(mut self) -> GpuVec3:
        """Returns `(sub_band, mid_band, high_band)` live spectral energy from `u_audio[2].xyz`."""
        return GpuVec3(
            self._emit_audio_slot_f32(8),
            self._emit_audio_slot_f32(9),
            self._emit_audio_slot_f32(10),
        )

    def audio_peak(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(11)

    def audio_lufs(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(12)

    def audio_rt60(mut self) -> GpuF32:
        return self._emit_audio_slot_f32(14)

    def audio_vec4(mut self, idx: Int) -> GpuVec4:
        var base = max(0, min(3, idx)) * 4
        return GpuVec4(
            self._emit_audio_slot_f32(base + 0),
            self._emit_audio_slot_f32(base + 1),
            self._emit_audio_slot_f32(base + 2),
            self._emit_audio_slot_f32(base + 3),
        )

    def param_block(self) -> ShaderParamBlock:
        return self._param_block.copy()

    def declare_ir_input_f32(mut self, name: String) -> GpuF32:
        var id = _mod(self.mod_addr)[].fresh_ir_input(name, IR_TYPE_F32, -1)
        self._ir_inputs.append(ShaderIrInput(id, name, IR_TYPE_F32, -1))
        return GpuF32(self.mod_addr, id)

    def declare_ir_input_u32(mut self, name: String) -> GpuU32:
        var id = _mod(self.mod_addr)[].fresh_ir_input(name, IR_TYPE_U32, -1)
        self._ir_inputs.append(ShaderIrInput(id, name, IR_TYPE_U32, -1))
        return GpuU32(self.mod_addr, id)

    def declare_ir_input_bool(mut self, name: String) -> GpuBool:
        var id = _mod(self.mod_addr)[].fresh_ir_input(name, IR_TYPE_BOOL, -1)
        self._ir_inputs.append(ShaderIrInput(id, name, IR_TYPE_BOOL, -1))
        return GpuBool(self.mod_addr, id)

    def build_ir(mut self, name: String, outputs: List[ShaderIrOutput]) -> ShaderIrGraph:
        """Returns the directly recorded `ShaderIrGraph` built by `ShaderDsl` (zero SPIR-V reverse-lifting)."""
        var g = _mod(self.mod_addr)[].build_direct_ir(
            name,
            self._ir_inputs,
            outputs,
            self._param_block,
        )
        var anchor = Int(self._box.unsafe_ptr())
        _ = anchor
        return g^

    @staticmethod
    def direct_ir_builder(
        name: String = "shader",
        stage_kind: Int = IR_STAGE_SURFACE,
        workgroup_x: Int = 8,
        workgroup_y: Int = 8,
        workgroup_z: Int = 1,
    ) -> ShaderIrBuilder:
        """Creates a direct `ShaderIrGraph` v2 authoring builder bypassing eager SPIR-V & `extract_ssa_ir()`."""
        var b = ShaderIrBuilder(name, stage_kind, workgroup_x, workgroup_y, workgroup_z)
        b.graph.direct_authored = True
        return b^

    @always_inline
    def global_id_x(mut self) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].invocation_axis(0))

    @always_inline
    def global_id_y(mut self) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].invocation_axis(1))

    @always_inline
    def global_id_z(mut self) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].invocation_axis(2))

    @always_inline
    def push_u32(mut self, index: Int) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].push_word(index))

    @always_inline
    def push_f32(mut self, index: Int) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].push_float(index))

    @always_inline
    def if_then(mut self, cond: GpuBool):
        _mod(self.mod_addr)[].begin_if(cond.id)

    @always_inline
    def else_branch(mut self):
        _mod(self.mod_addr)[].begin_else()

    @always_inline
    def end_if(mut self):
        _mod(self.mod_addr)[].end_if()

    @always_inline
    def begin_loop(mut self):
        _mod(self.mod_addr)[].begin_loop()

    @always_inline
    def break_if(mut self, cond: GpuBool):
        _mod(self.mod_addr)[].break_if(cond.id)

    @always_inline
    def continue_if(mut self, cond: GpuBool):
        _mod(self.mod_addr)[].continue_if(cond.id)

    @always_inline
    def end_loop(mut self):
        _mod(self.mod_addr)[].end_loop()

    @always_inline
    def return_if(mut self, cond: GpuBool):
        _mod(self.mod_addr)[].return_if(cond.id)

    @always_inline
    def shared_array_f32[Size: Int](mut self) -> GpuSharedArrayF32[Size]:
        var pair = _mod(self.mod_addr)[].workgroup_array_f32(Size)
        return GpuSharedArrayF32[Size](self.mod_addr, pair[0], pair[1])

    @always_inline
    def shared_array_u32[Size: Int](mut self) -> GpuSharedArrayU32[Size]:
        var pair = _mod(self.mod_addr)[].workgroup_array_u32(Size)
        return GpuSharedArrayU32[Size](self.mod_addr, pair[0], pair[1])

    @always_inline
    def workgroup_barrier(mut self):
        _mod(self.mod_addr)[].workgroup_barrier()

    @always_inline
    def memory_barrier(mut self, mem_scope: UInt32 = 2, mem_semantics: UInt32 = 264):
        _mod(self.mod_addr)[].memory_barrier(mem_scope, mem_semantics)

    @always_inline
    def subgroup_elect(mut self) -> GpuBool:
        return GpuBool(self.mod_addr, _mod(self.mod_addr)[].subgroup_elect())

    @always_inline
    def subgroup_ballot(mut self, pred: GpuBool) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].subgroup_ballot_x(pred.id))

    @always_inline
    def subgroup_add_f32(mut self, val: GpuF32) -> GpuF32:
        return GpuF32(self.mod_addr, _mod(self.mod_addr)[].subgroup_fadd(val.id))

    @always_inline
    def subgroup_add_u32(mut self, val: GpuU32) -> GpuU32:
        return GpuU32(self.mod_addr, _mod(self.mod_addr)[].subgroup_iadd(val.id))

    @always_inline
    def ray_query_hit_t(
        mut self,
        origin: GpuVec3,
        dir: GpuVec3,
        t_min: GpuF32,
        t_max: GpuF32,
        tlas_binding: Int = 25,
    ) -> GpuF32:
        """Traces a hardware `SPV_KHR_ray_query` ray and returns committed hit distance `t` (`-1.0` on miss)."""
        var h = _mod(self.mod_addr)
        var orig_v3 = h[].vec3(origin.x_id, origin.y_id, origin.z_id)
        var dir_v3 = h[].vec3(dir.x_id, dir.y_id, dir.z_id)
        return GpuF32(self.mod_addr, h[].ray_query_hit_t(orig_v3, dir_v3, t_min.id, t_max.id, tlas_binding))

    @always_inline
    def ray_query_occluded(
        mut self,
        origin: GpuVec3,
        dir: GpuVec3,
        t_min: GpuF32,
        t_max: GpuF32,
        tlas_binding: Int = 25,
    ) -> GpuBool:
        """Traces an opaque first-hit `SPV_KHR_ray_query` visibility ray and returns `True` if occluded."""
        var h = _mod(self.mod_addr)
        var orig_v3 = h[].vec3(origin.x_id, origin.y_id, origin.z_id)
        var dir_v3 = h[].vec3(dir.x_id, dir.y_id, dir.z_id)
        return GpuBool(self.mod_addr, h[].ray_query_occluded(orig_v3, dir_v3, t_min.id, t_max.id, tlas_binding))

    @always_inline
    def storage_image_2d(mut self, binding: Int, set: Int = 0, format: UInt32 = IMAGE_FORMAT_RGBA16F) -> StorageImage2D:
        var pair = _mod(self.mod_addr)[].storage_image_2d(binding, set, format)
        return StorageImage2D(self.mod_addr, pair[0], pair[1])

    def finish(mut self) -> List[UInt32]:
        var h = _mod(self.mod_addr)
        var words: List[UInt32]
        if h[].ir_only:
            var empty_outs = List[ShaderIrOutput]()
            var ir = h[].build_direct_ir("shader", self._ir_inputs, empty_outs, self._param_block)
            words = lower_ir_to_spirv(ir)
        else:
            words = h[].mod.finish()
        var anchor = Int(self._box.unsafe_ptr())
        _ = anchor
        return words^


# ============================================================================
# 9. Pre-Emission IR Validator, `ShaderIrBuilder` & Multi-Stage SPIR-V Lowering
# ============================================================================

comptime _OP_S_LESS_THAN: UInt32 = 177
comptime _OP_S_GREATER_THAN_EQUAL: UInt32 = 175


struct IrValidationResult(Copyable, Movable):
    """Pre-emission SSA def-use, type, binding, and structured control-flow validation report."""
    var valid: Bool
    var errors: List[String]
    var ssa_defs: Int
    var checked_uses: Int
    var checked_bindings: Int

    def __init__(out self):
        self.valid = True
        self.errors = List[String]()
        self.ssa_defs = 0
        self.checked_uses = 0
        self.checked_bindings = 0

    def fail(mut self, msg: String):
        self.valid = False
        self.errors.append(msg)


def _check_ssa_use(
    mut res: IrValidationResult,
    defined: _IrIdMap[Int],
    uid: UInt32,
    inst_idx: Int,
    expected_type: Int = -1,
):
    if uid == 0:
        return
    res.checked_uses += 1
    var found = defined.get(Int(uid))
    if not found:
        res.fail("inst[" + String(inst_idx) + "] uses undefined SSA %" + String(uid))
        return
    if expected_type >= 0 and found.value() != expected_type:
        # Allow u32/i32 bit-compatible operands for bitwise/shift/select ops when explicitly unchecked
        res.fail(
            "inst[" + String(inst_idx) + "] type mismatch on %" + String(uid)
            + ": got " + ir_type_name(found.value()) + ", expected " + ir_type_name(expected_type)
        )


def validate_ir(ir: ShaderIrGraph) -> IrValidationResult:
    """Validates `ShaderIrGraph` v2 SSA def-before-use, types, buffer/LDS bindings, and CFG balance."""
    var res = IrValidationResult()
    if ir.stage_meta.stage_kind < IR_STAGE_SURFACE or ir.stage_meta.stage_kind > IR_STAGE_FRAGMENT:
        res.fail("invalid stage_kind=" + String(ir.stage_meta.stage_kind))
    if ir.stage_meta.stage_kind == IR_STAGE_COMPUTE:
        if ir.stage_meta.workgroup_x <= 0 or ir.stage_meta.workgroup_y <= 0 or ir.stage_meta.workgroup_z <= 0:
            res.fail("compute workgroup dimensions must be positive")

    var buf_bindings = Dict[Int, Bool]()
    for i in range(len(ir.buffers)):
        var b = ir.buffers[i].binding
        res.checked_bindings += 1
        if b < 0:
            res.fail("negative buffer binding " + String(b))
        elif buf_bindings.get(b):
            res.fail("duplicate buffer binding " + String(b))
        else:
            buf_bindings[b] = True

    var lds_ids = Dict[Int, Bool]()
    for i in range(len(ir.lds_arrays)):
        var lid = Int(ir.lds_arrays[i].id)
        res.checked_bindings += 1
        if lid <= 0 or ir.lds_arrays[i].count <= 0:
            res.fail("invalid LDS declaration id=" + String(lid))
        elif lds_ids.get(lid):
            res.fail("duplicate LDS id " + String(lid))
        else:
            lds_ids[lid] = True

    var img_bindings = Dict[Int, Bool]()
    for i in range(len(ir.images)):
        var b = ir.images[i].binding
        res.checked_bindings += 1
        if b < 0:
            res.fail("negative image binding " + String(b))
        elif img_bindings.get(b):
            res.fail("duplicate image binding " + String(b))
        else:
            img_bindings[b] = True

    var defined = _IrIdMap[Int](len(ir.insts))
    # LIFO structured-CFG merge-nesting stack: 1 = IF_THEN, 2 = IF_ELSE, 3 = LOOP
    var cfg_stack = List[Int]()

    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if op == IR_OP_NOP:
            continue

        # Structured-CFG merge-nesting validation (LIFO stack rejects cross-nested merges & duplicate else)
        if op == IR_OP_IF_BEGIN:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
            cfg_stack.append(1)
        elif op == IR_OP_ELSE:
            if len(cfg_stack) == 0:
                res.fail("inst[" + String(i) + "] else without matching if_begin")
            elif cfg_stack[len(cfg_stack) - 1] == 2:
                res.fail("inst[" + String(i) + "] duplicate else inside same if block")
            elif cfg_stack[len(cfg_stack) - 1] != 1:
                res.fail("inst[" + String(i) + "] cross-nested else inside loop block")
            else:
                cfg_stack[len(cfg_stack) - 1] = 2
        elif op == IR_OP_IF_END:
            if len(cfg_stack) == 0:
                res.fail("inst[" + String(i) + "] if_end without matching if_begin")
            elif cfg_stack[len(cfg_stack) - 1] == 3:
                res.fail("inst[" + String(i) + "] cross-nested if_end before loop_end")
            else:
                _ = cfg_stack.pop()
        elif op == IR_OP_LOOP_BEGIN:
            cfg_stack.append(3)
        elif op == IR_OP_BREAK_IF or op == IR_OP_CONTINUE_IF:
            var in_loop = False
            for ci in range(len(cfg_stack)):
                if cfg_stack[ci] == 3:
                    in_loop = True
                    break
            if not in_loop:
                res.fail("inst[" + String(i) + "] break_if/continue_if outside loop")
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
        elif op == IR_OP_LOOP_END:
            if len(cfg_stack) == 0:
                res.fail("inst[" + String(i) + "] loop_end without matching loop_begin")
            elif cfg_stack[len(cfg_stack) - 1] != 3:
                res.fail("inst[" + String(i) + "] cross-nested loop_end before if_end")
            else:
                _ = cfg_stack.pop()
        elif op == IR_OP_RETURN_IF:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
        elif (
            op == IR_OP_STORAGE_LOAD_U32 or op == IR_OP_STORAGE_LOAD_F32
            or op == IR_OP_STORAGE_STORE_U32 or op == IR_OP_STORAGE_STORE_F32
            or op == IR_OP_ATOMIC_ADD_U32
        ):
            res.checked_bindings += 1
            if not buf_bindings.get(Int(ins.const_u32)):
                res.fail("inst[" + String(i) + "] references undeclared buffer binding " + String(ins.const_u32))
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
            if op == IR_OP_STORAGE_STORE_U32 or op == IR_OP_ATOMIC_ADD_U32:
                _check_ssa_use(res, defined, ins.b, i, IR_TYPE_U32)
            elif op == IR_OP_STORAGE_STORE_F32:
                _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
        elif (
            op == IR_OP_LDS_LOAD_U32 or op == IR_OP_LDS_LOAD_F32
            or op == IR_OP_LDS_STORE_U32 or op == IR_OP_LDS_STORE_F32
        ):
            res.checked_bindings += 1
            if not lds_ids.get(Int(ins.const_u32)):
                res.fail("inst[" + String(i) + "] references undeclared LDS id " + String(ins.const_u32))
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
            if op == IR_OP_LDS_STORE_U32:
                _check_ssa_use(res, defined, ins.b, i, IR_TYPE_U32)
            elif op == IR_OP_LDS_STORE_F32:
                _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
        elif op == IR_OP_IMAGE_LOAD_RGBA or op == IR_OP_IMAGE_STORE_RGBA:
            res.checked_bindings += 1
            if not img_bindings.get(Int(ins.const_u32)):
                res.fail("inst[" + String(i) + "] references undeclared storage image binding " + String(ins.const_u32))
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_UVEC2)
            if op == IR_OP_IMAGE_STORE_RGBA:
                _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC4)
        elif (
            op == IR_OP_FNEG or op == IR_OP_FABS or op == IR_OP_FLOOR or op == IR_OP_FRACT
            or op == IR_OP_SIN or op == IR_OP_COS or op == IR_OP_EXP2 or op == IR_OP_LOG2
            or op == IR_OP_SQRT or op == IR_OP_RSQRT or op == IR_OP_F_TO_U or op == IR_OP_F_TO_S
            or op == IR_OP_BITCAST_U32 or op == IR_OP_SUBGROUP_ADD_F32
        ):
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
        elif op == IR_OP_FADD or op == IR_OP_FSUB or op == IR_OP_FMUL or op == IR_OP_FDIV or op == IR_OP_FMIN or op == IR_OP_FMAX or op == IR_OP_POW or op == IR_OP_ATAN2 or op == IR_OP_FLT or op == IR_OP_FGT or op == IR_OP_FGE or op == IR_OP_FLE:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
        elif op == IR_OP_FMA or op == IR_OP_FCLAMP:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_F32)
        elif (
            op == IR_OP_IADD or op == IR_OP_ISUB or op == IR_OP_IMUL or op == IR_OP_UDIV or op == IR_OP_UMOD
            or op == IR_OP_BIT_AND or op == IR_OP_BIT_OR or op == IR_OP_BIT_XOR
            or op == IR_OP_SHL or op == IR_OP_SHR or op == IR_OP_SAR
            or op == IR_OP_UMIN or op == IR_OP_UMAX or op == IR_OP_ULT or op == IR_OP_UGE
        ):
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_U32)
        elif op == IR_OP_IEQ or op == IR_OP_INE:
            _check_ssa_use(res, defined, ins.a, i)
            _check_ssa_use(res, defined, ins.b, i)
            var ta = defined.get(Int(ins.a))
            var tb = defined.get(Int(ins.b))
            if Bool(ta) and Bool(tb) and ta.value() != tb.value():
                res.fail("inst[" + String(i) + "] ieq/ine operand type mismatch (" + String(ta.value()) + " vs " + String(tb.value()) + ")")
        elif op == IR_OP_U_TO_F or op == IR_OP_BITCAST_F32 or op == IR_OP_SUBGROUP_ADD_U32 or op == IR_OP_UNPACK_F16X2:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
        elif op == IR_OP_PACK_F16X2:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
        elif op == IR_OP_SADD or op == IR_OP_SSUB or op == IR_OP_SMUL or op == IR_OP_SLT or op == IR_OP_SGE:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_I32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_I32)
        elif op == IR_OP_S_TO_F:
            _check_ssa_use(res, defined, ins.a, i)
            var ta = defined.get(Int(ins.a))
            if Bool(ta) and ta.value() != IR_TYPE_I32 and ta.value() != IR_TYPE_U32:
                res.fail("inst[" + String(i) + "] s_to_f expects i32/u32 operand, got type " + String(ta.value()))
        elif op == IR_OP_CONSTRUCT_VEC2:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
        elif op == IR_OP_CONSTRUCT_VEC3:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_F32)
        elif op == IR_OP_CONSTRUCT_VEC4:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.d, i, IR_TYPE_F32)
        elif op == IR_OP_CONSTRUCT_UVEC2:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_U32)
        elif op == IR_OP_VEC_DOT:
            _check_ssa_use(res, defined, ins.a, i)
            _check_ssa_use(res, defined, ins.b, i)
            var ta = defined.get(Int(ins.a))
            var tb = defined.get(Int(ins.b))
            if Bool(ta) and (ta.value() < IR_TYPE_VEC2 or ta.value() > IR_TYPE_VEC4):
                res.fail("inst[" + String(i) + "] vec_dot expects vec2/3/4, got type " + String(ta.value()))
            if Bool(ta) and Bool(tb) and ta.value() != tb.value():
                res.fail("inst[" + String(i) + "] vec_dot operand type mismatch")
        elif op == IR_OP_VEC_CROSS:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_VEC3)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC3)
        elif op == IR_OP_EXTRACT:
            _check_ssa_use(res, defined, ins.a, i)
            var ta = defined.get(Int(ins.a))
            if ta:
                var tk = ta.value()
                var max_lane = 2 if (tk == IR_TYPE_VEC2 or tk == IR_TYPE_UVEC2) else (3 if tk == IR_TYPE_VEC3 else (4 if tk == IR_TYPE_VEC4 else 0))
                if max_lane == 0:
                    res.fail("inst[" + String(i) + "] extract on non-vector type " + String(tk))
                elif Int(ins.const_u32) >= max_lane:
                    res.fail("inst[" + String(i) + "] extract lane " + String(ins.const_u32) + " out of bounds")
        elif op == IR_OP_MAT4_CONSTRUCT:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_VEC4)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC4)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_VEC4)
            _check_ssa_use(res, defined, ins.d, i, IR_TYPE_VEC4)
        elif op == IR_OP_MAT4_MUL_VEC4:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_MAT4)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC4)
        elif op == IR_OP_MAT4_MUL_MAT4:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_MAT4)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_MAT4)
        elif op == IR_OP_SAMPLE_2D:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_VEC2)
        elif op == IR_OP_SAMPLE_LOD:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC2)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_F32)
        elif op == IR_OP_SAMPLE_GRAD:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_U32)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC2)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_VEC2)
            _check_ssa_use(res, defined, ins.d, i, IR_TYPE_VEC2)
        elif op == IR_OP_SELECT_F32:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_F32)
        elif op == IR_OP_SELECT_U32:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
            _check_ssa_use(res, defined, ins.b, i)
            _check_ssa_use(res, defined, ins.c, i)
        elif op == IR_OP_LOGICAL_AND or op == IR_OP_LOGICAL_OR:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_BOOL)
        elif op == IR_OP_LOGICAL_NOT or op == IR_OP_SUBGROUP_BALLOT:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_BOOL)
        elif op == IR_OP_RAY_QUERY:
            _check_ssa_use(res, defined, ins.a, i, IR_TYPE_VEC3)
            _check_ssa_use(res, defined, ins.b, i, IR_TYPE_VEC3)
            _check_ssa_use(res, defined, ins.c, i, IR_TYPE_F32)
            _check_ssa_use(res, defined, ins.d, i, IR_TYPE_F32)
        elif op != IR_OP_BUFFER_OP:
            _check_ssa_use(res, defined, ins.a, i)
            _check_ssa_use(res, defined, ins.b, i)
            _check_ssa_use(res, defined, ins.c, i)
            _check_ssa_use(res, defined, ins.d, i)

        if ins.result_id != 0:
            if defined.get(Int(ins.result_id)):
                res.fail("duplicate SSA definition of %" + String(ins.result_id) + " at inst[" + String(i) + "]")
            else:
                defined[Int(ins.result_id)] = ins.result_type
                res.ssa_defs += 1

    if len(cfg_stack) != 0:
        var top = cfg_stack[len(cfg_stack) - 1]
        if top == 3:
            res.fail("unclosed loop_begin block (stack_depth=" + String(len(cfg_stack)) + ")")
        else:
            res.fail("unclosed if_begin block (stack_depth=" + String(len(cfg_stack)) + ")")

    for i in range(len(ir.outputs)):
        if ir.outputs[i].id != 0 and not defined.get(Int(ir.outputs[i].id)):
            res.fail("output '" + ir.outputs[i].name + "' references undefined SSA %" + String(ir.outputs[i].id))

    return res^


struct ShaderIrBuilder(Copyable, Movable):
    """IR-first shader builder that constructs a target-agnostic `ShaderIrGraph` v2 directly
    (compute, vertex, fragment, or surface) before validating, optimizing (const-fold/CSE/DCE),
    and lowering to SPIR-V 1.5, WGSL, or GLSL ES 3.00/3.10."""
    var graph: ShaderIrGraph
    var next_id: UInt32

    def __init__(
        out self,
        name: String = "kernel",
        stage_kind: Int = IR_STAGE_COMPUTE,
        workgroup_x: Int = 64,
        workgroup_y: Int = 1,
        workgroup_z: Int = 1,
        push_words: Int = 0,
    ):
        self.graph = ShaderIrGraph(name)
        self.graph.stage_meta = IrStageMeta(stage_kind, workgroup_x, workgroup_y, workgroup_z, 0)
        self.graph.push_word_count = push_words
        self.next_id = 1

    def _alloc_id(mut self) -> UInt32:
        var id = self.next_id
        self.next_id += 1
        return id

    def add_storage_buffer(
        mut self, binding: Int, name: String, elem_type: Int = IR_TYPE_U32, read_only: Bool = False
    ) -> UInt32:
        var bid = UInt32(binding)
        self.graph.buffers.append(IrBufferBinding(binding, name, elem_type, read_only, False))
        return bid

    def add_lds_array(mut self, name: String, elem_type: Int, count: Int) -> UInt32:
        var id = self._alloc_id()
        self.graph.lds_arrays.append(IrLdsDecl(id, name, elem_type, max(1, count)))
        return id

    def stage_input(mut self, location: Int, type_kind: Int, name: String) -> UInt32:
        var id = self._alloc_id()
        self.graph.inputs.append(ShaderIrInput(id, name, type_kind, -1))
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_STAGE_INPUT, result_id=id, result_type=type_kind, const_u32=UInt32(location), label=name)
        )
        return id

    def stage_output(mut self, location: Int, val_id: UInt32, type_kind: Int, name: String):
        self.graph.outputs.append(ShaderIrOutput(name, val_id, type_kind))
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_STAGE_OUTPUT, a=val_id, result_type=type_kind, const_u32=UInt32(location), label=name)
        )

    def const_f32(mut self, v: Float32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_CONST_F32, result_id=id, result_type=IR_TYPE_F32, const_u32=bitcast[DType.uint32](v), const_f32=v)
        )
        return id

    def const_u32(mut self, v: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_CONST_U32, result_id=id, result_type=IR_TYPE_U32, const_u32=v))
        return id

    def const_i32(mut self, v: Int32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_CONST_I32, result_id=id, result_type=IR_TYPE_I32, const_u32=bitcast[DType.uint32](v))
        )
        return id

    def const_bool(mut self, v: Bool) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_CONST_BOOL, result_id=id, result_type=IR_TYPE_BOOL, const_u32=UInt32(1) if v else UInt32(0))
        )
        return id

    def global_id_x(mut self) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_GLOBAL_ID_X, result_id=id, result_type=IR_TYPE_U32))
        return id

    def global_id_y(mut self) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_GLOBAL_ID_Y, result_id=id, result_type=IR_TYPE_U32))
        return id

    def local_id_x(mut self) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LOCAL_ID_X, result_id=id, result_type=IR_TYPE_U32))
        return id

    def workgroup_id_x(mut self) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_WORKGROUP_ID_X, result_id=id, result_type=IR_TYPE_U32))
        return id

    def push_u32(mut self, word_index: Int) -> UInt32:
        if word_index + 1 > self.graph.push_word_count:
            self.graph.push_word_count = word_index + 1
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_PUSH_U32, result_id=id, result_type=IR_TYPE_U32, const_u32=UInt32(word_index)))
        return id

    def push_f32(mut self, word_index: Int) -> UInt32:
        if word_index + 1 > self.graph.push_word_count:
            self.graph.push_word_count = word_index + 1
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_PUSH_F32, result_id=id, result_type=IR_TYPE_F32, const_u32=UInt32(word_index)))
        return id

    def storage_load_u32(mut self, binding: UInt32, idx: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_STORAGE_LOAD_U32, result_id=id, result_type=IR_TYPE_U32, a=idx, const_u32=binding)
        )
        return id

    def storage_load_f32(mut self, binding: UInt32, idx: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_STORAGE_LOAD_F32, result_id=id, result_type=IR_TYPE_F32, a=idx, const_u32=binding)
        )
        return id

    def storage_store_u32(mut self, binding: UInt32, idx: UInt32, val: UInt32):
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_STORAGE_STORE_U32, a=idx, b=val, const_u32=binding)
        )

    def storage_store_f32(mut self, binding: UInt32, idx: UInt32, val: UInt32):
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_STORAGE_STORE_F32, a=idx, b=val, const_u32=binding)
        )

    def atomic_add_u32(mut self, binding: UInt32, idx: UInt32, val: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_ATOMIC_ADD_U32, result_id=id, result_type=IR_TYPE_U32, a=idx, b=val, const_u32=binding)
        )
        return id

    def lds_load_u32(mut self, lds_id: UInt32, idx: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_LDS_LOAD_U32, result_id=id, result_type=IR_TYPE_U32, a=idx, const_u32=lds_id)
        )
        return id

    def lds_load_f32(mut self, lds_id: UInt32, idx: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_LDS_LOAD_F32, result_id=id, result_type=IR_TYPE_F32, a=idx, const_u32=lds_id)
        )
        return id

    def lds_store_u32(mut self, lds_id: UInt32, idx: UInt32, val: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LDS_STORE_U32, a=idx, b=val, const_u32=lds_id))

    def lds_store_f32(mut self, lds_id: UInt32, idx: UInt32, val: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LDS_STORE_F32, a=idx, b=val, const_u32=lds_id))

    def workgroup_barrier(mut self):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_WORKGROUP_BARRIER))

    def fadd(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_FADD, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fsub(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_FSUB, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fmul(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_FMUL, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fdiv(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_FDIV, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def fma(mut self, a: UInt32, b: UInt32, c: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_FMA, result_id=id, result_type=IR_TYPE_F32, a=a, b=b, c=c))
        return id

    def atan2(mut self, y: UInt32, x: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_ATAN2, result_id=id, result_type=IR_TYPE_F32, a=y, b=x))
        return id

    def pow(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_POW, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def exp2(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_EXP2, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def log2(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LOG2, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def vec2(mut self, x: UInt32, y: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_CONSTRUCT_VEC2, result_id=id, result_type=IR_TYPE_VEC2, a=x, b=y))
        return id

    def uvec2(mut self, x: UInt32, y: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_CONSTRUCT_UVEC2, result_id=id, result_type=IR_TYPE_UVEC2, a=x, b=y))
        return id

    def vec3(mut self, x: UInt32, y: UInt32, z: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_CONSTRUCT_VEC3, result_id=id, result_type=IR_TYPE_VEC3, a=x, b=y, c=z))
        return id

    def vec4(mut self, x: UInt32, y: UInt32, z: UInt32, w: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_CONSTRUCT_VEC4, result_id=id, result_type=IR_TYPE_VEC4, a=x, b=y, c=z, d=w))
        return id

    def extract(mut self, vec_id: UInt32, comp: UInt32, result_type: Int = IR_TYPE_F32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_EXTRACT, result_id=id, result_type=result_type, a=vec_id, const_u32=comp))
        return id

    def pack_f16x2(mut self, x: UInt32, y: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_PACK_F16X2, result_id=id, result_type=IR_TYPE_U32, a=x, b=y))
        return id

    def unpack_f16x2(mut self, packed: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_UNPACK_F16X2, result_id=id, result_type=IR_TYPE_VEC2, a=packed))
        return id

    def vec_dot(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_VEC_DOT, result_id=id, result_type=IR_TYPE_F32, a=a, b=b))
        return id

    def vec_cross(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_VEC_CROSS, result_id=id, result_type=IR_TYPE_VEC3, a=a, b=b))
        return id

    def iadd(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_IADD, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def isub(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_ISUB, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def imul(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_IMUL, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def sadd(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SADD, result_id=id, result_type=IR_TYPE_I32, a=a, b=b))
        return id

    def ssub(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SSUB, result_id=id, result_type=IR_TYPE_I32, a=a, b=b))
        return id

    def smul(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SMUL, result_id=id, result_type=IR_TYPE_I32, a=a, b=b))
        return id

    def slt(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SLT, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def sge(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SGE, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def s_to_f(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_S_TO_F, result_id=id, result_type=IR_TYPE_F32, a=a))
        return id

    def f_to_s(mut self, a: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_F_TO_S, result_id=id, result_type=IR_TYPE_I32, a=a))
        return id

    def sar(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SAR, result_id=id, result_type=IR_TYPE_U32, a=a, b=b))
        return id

    def uge(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_UGE, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def ult(mut self, a: UInt32, b: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_ULT, result_id=id, result_type=IR_TYPE_BOOL, a=a, b=b))
        return id

    def var_f32(mut self) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_VAR_F32, result_id=id, result_type=IR_TYPE_F32))
        return id

    def var_u32(mut self) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_VAR_U32, result_id=id, result_type=IR_TYPE_U32))
        return id

    def load_var(mut self, var_id: UInt32, elem_type: Int = IR_TYPE_F32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LOAD_VAR, result_id=id, result_type=elem_type, a=var_id))
        return id

    def store_var(mut self, var_id: UInt32, val_id: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_STORE_VAR, a=var_id, b=val_id))

    def subgroup_add_f32(mut self, val: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SUBGROUP_ADD_F32, result_id=id, result_type=IR_TYPE_F32, a=val))
        return id

    def ray_query_hit_t(
        mut self,
        origin_v3: UInt32,
        dir_v3: UInt32,
        t_min_f32: UInt32,
        t_max_f32: UInt32,
        tlas_binding: UInt32 = 25,
    ) -> UInt32:
        self.graph.is_portable = False
        self.graph.non_portable_reason = String("ray_query")
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_RAY_QUERY,
                result_id=id,
                result_type=IR_TYPE_F32,
                a=origin_v3,
                b=dir_v3,
                c=t_min_f32,
                d=t_max_f32,
                const_u32=tlas_binding,
                label="hit_t",
            )
        )
        return id

    def ray_query_occluded(
        mut self,
        origin_v3: UInt32,
        dir_v3: UInt32,
        t_min_f32: UInt32,
        t_max_f32: UInt32,
        tlas_binding: UInt32 = 25,
    ) -> UInt32:
        self.graph.is_portable = False
        self.graph.non_portable_reason = String("ray_query")
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_RAY_QUERY,
                result_id=id,
                result_type=IR_TYPE_BOOL,
                a=origin_v3,
                b=dir_v3,
                c=t_min_f32,
                d=t_max_f32,
                const_u32=tlas_binding,
                label="occluded",
            )
        )
        return id

    def subgroup_add_u32(mut self, val: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(ShaderIrInst.make(IR_OP_SUBGROUP_ADD_U32, result_id=id, result_type=IR_TYPE_U32, a=val))
        return id

    def return_if(mut self, cond: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_RETURN_IF, a=cond))

    def if_begin(mut self, cond: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_IF_BEGIN, a=cond))

    def if_else(mut self):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_ELSE))

    def if_end(mut self):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_IF_END))

    def loop_begin(mut self):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LOOP_BEGIN))

    def break_if(mut self, cond: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_BREAK_IF, a=cond))

    def continue_if(mut self, cond: UInt32):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_CONTINUE_IF, a=cond))

    def loop_end(mut self):
        self.graph.insts.append(ShaderIrInst.make(IR_OP_LOOP_END))

    def declare_image(
        mut self,
        binding: Int,
        name: String = "img",
        format_code: UInt32 = IMAGE_FORMAT_RGBA16F,
        read_only: Bool = False,
    ) -> Int:
        self.graph.images.append(IrImageDecl(binding, name, format_code, read_only))
        return binding

    def surface_input(mut self, name: String, type_kind: Int = IR_TYPE_F32) -> UInt32:
        var id = self._alloc_id()
        self.graph.inputs.append(ShaderIrInput(id, name, type_kind, -1))
        self.graph.insts.append(ShaderIrInst.make(IR_OP_INPUT, result_id=id, result_type=type_kind, label=name))
        return id

    def surface_param(mut self, slot: Int, default_val: Float32 = 0.0, name: String = "") -> UInt32:
        var clamped = max(0, min(SHADER_PARAM_MAX_FLOATS - 1, slot))
        var pname = name if name.byte_length() > 0 else ("param_" + String(clamped))
        self.graph.params.values[clamped] = default_val
        var id = self._alloc_id()
        self.graph.inputs.append(ShaderIrInput(id, pname, IR_TYPE_F32, clamped))
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_PARAM_F32,
                result_id=id,
                result_type=IR_TYPE_F32,
                const_u32=UInt32(clamped),
                const_f32=default_val,
                label=pname,
            )
        )
        return id

    def surface_output(mut self, name: String, val_id: UInt32, type_kind: Int = IR_TYPE_F32):
        self.graph.outputs.append(ShaderIrOutput(name, val_id, type_kind))

    def stage_input(mut self, location: Int, name: String, type_kind: Int = IR_TYPE_VEC4) -> UInt32:
        var id = self._alloc_id()
        self.graph.inputs.append(ShaderIrInput(id, name, type_kind, location))
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_STAGE_INPUT,
                result_id=id,
                result_type=type_kind,
                const_u32=UInt32(max(0, location)),
                label=name,
            )
        )
        return id

    def stage_output(mut self, location: Int, name: String, val_id: UInt32, type_kind: Int = IR_TYPE_VEC4):
        self.graph.outputs.append(ShaderIrOutput(name, val_id, type_kind))
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_STAGE_OUTPUT,
                result_type=type_kind,
                a=val_id,
                const_u32=UInt32(max(0, location)),
                label=name,
            )
        )

    def mat4_construct(mut self, c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_MAT4_CONSTRUCT, result_id=id, result_type=IR_TYPE_MAT4, a=c0, b=c1, c=c2, d=c3)
        )
        return id

    def mat4_mul_vec4(mut self, mat_id: UInt32, vec_id: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_MAT4_MUL_VEC4, result_id=id, result_type=IR_TYPE_VEC4, a=mat_id, b=vec_id)
        )
        return id

    def mat4_mul_mat4(mut self, m0_id: UInt32, m1_id: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(IR_OP_MAT4_MUL_MAT4, result_id=id, result_type=IR_TYPE_MAT4, a=m0_id, b=m1_id)
        )
        return id

    def sample_2d(mut self, uv_id: UInt32, tex_binding: Int = 1) -> UInt32:
        self.graph.uses_texture = True
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_SAMPLE_2D,
                result_id=id,
                result_type=IR_TYPE_VEC4,
                a=uv_id,
                const_u32=UInt32(max(0, tex_binding)),
            )
        )
        return id

    def sample_lod(mut self, slot_id: UInt32, uv_id: UInt32, lod_id: UInt32) -> UInt32:
        self.graph.uses_texture = True
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_SAMPLE_LOD,
                result_id=id,
                result_type=IR_TYPE_VEC4,
                a=slot_id,
                b=uv_id,
                c=lod_id,
            )
        )
        return id

    def image_load_rgba(mut self, binding: Int, uvec2_coord: UInt32) -> UInt32:
        var id = self._alloc_id()
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_IMAGE_LOAD_RGBA,
                result_id=id,
                result_type=IR_TYPE_VEC4,
                a=uvec2_coord,
                const_u32=UInt32(max(0, binding)),
            )
        )
        return id

    def image_store_rgba(mut self, binding: Int, uvec2_coord: UInt32, rgba_val: UInt32):
        self.graph.insts.append(
            ShaderIrInst.make(
                IR_OP_IMAGE_STORE_RGBA,
                a=uvec2_coord,
                b=rgba_val,
                const_u32=UInt32(max(0, binding)),
            )
        )

    def build(mut self, optimize: Bool = True) -> ShaderIrGraph:
        self.graph.direct_authored = True
        if optimize:
            _ = self.graph.optimize_ir()
        else:
            self.graph.rebuild_blocks()
        return self.graph.copy()


def _spirv_type_for_ir(m: AaaSpirvModule, tk: Int) -> UInt32:
    if tk == IR_TYPE_VEC4:
        return m.type_vec4
    if tk == IR_TYPE_VEC3:
        return m.type_vec3
    if tk == IR_TYPE_VEC2:
        return m.type_vec2
    if tk == IR_TYPE_UVEC2:
        return m.type_uvec2
    if tk == IR_TYPE_U32 or tk == IR_TYPE_I32:
        return m.type_uint
    if tk == IR_TYPE_BOOL:
        return m.type_bool
    return m.type_float


def _lower_mat4_mul_vec4_spirv(
    mut m: AaaSpirvModule, cols: StaticTuple[UInt32, 4], v: UInt32
) -> UInt32:
    var vx = m.extract_f(v, 0)
    var vy = m.extract_f(v, 1)
    var vz = m.extract_f(v, 2)
    var vw = m.extract_f(v, 3)
    var c0 = cols[0]; var c1 = cols[1]; var c2 = cols[2]; var c3 = cols[3]
    var rx = m.fma(m.extract_f(c0, 0), vx, m.fma(m.extract_f(c1, 0), vy, m.fma(m.extract_f(c2, 0), vz, m.fmul(m.extract_f(c3, 0), vw))))
    var ry = m.fma(m.extract_f(c0, 1), vx, m.fma(m.extract_f(c1, 1), vy, m.fma(m.extract_f(c2, 1), vz, m.fmul(m.extract_f(c3, 1), vw))))
    var rz = m.fma(m.extract_f(c0, 2), vx, m.fma(m.extract_f(c1, 2), vy, m.fma(m.extract_f(c2, 2), vz, m.fmul(m.extract_f(c3, 2), vw))))
    var rw = m.fma(m.extract_f(c0, 3), vx, m.fma(m.extract_f(c1, 3), vy, m.fma(m.extract_f(c2, 3), vz, m.fmul(m.extract_f(c3, 3), vw))))
    return m.vec4(rx, ry, rz, rw)


def lower_ir_body_into_spirv(
    ir: ShaderIrGraph,
    mut m: AaaSpirvModule,
    input_map: Dict[String, UInt32],
    param_map: Dict[Int, UInt32],
    buf_map: Dict[Int, UInt32],
    lds_ptr_map: Dict[Int, UInt32],
    lds_var_map: Dict[Int, UInt32],
    bindless_var: UInt32 = 0,
    bindless_ptr_type: UInt32 = 0,
    tlas_var: UInt32 = 0,
) -> Dict[String, UInt32]:
    """Lowers an optimized `ShaderIrGraph` v2 instruction stream directly into an existing `AaaSpirvModule`."""
    var id_map = _IrIdMap[UInt32](len(ir.insts))
    var type_map = _IrIdMap[Int](len(ir.insts))
    var mat4_cols = Dict[Int, StaticTuple[UInt32, 4]]()
    var img_type_map = Dict[Int, UInt32]()
    var img_var_map = Dict[Int, UInt32]()
    var tlas_map = Dict[Int, UInt32]()
    if tlas_var != 0:
        tlas_map[23] = tlas_var
    for ii in range(len(ir.images)):
        ref im = ir.images[ii]
        var pair = m.storage_image_2d(im.binding, 0, im.format_code)
        img_type_map[im.binding] = pair[0]
        img_var_map[im.binding] = pair[1]

    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if op == IR_OP_NOP:
            continue
        var a = id_map.get(Int(ins.a)).or_else(UInt32(0))
        var b = id_map.get(Int(ins.b)).or_else(UInt32(0))
        var c = id_map.get(Int(ins.c)).or_else(UInt32(0))
        var d = id_map.get(Int(ins.d)).or_else(UInt32(0))
        var out_id = UInt32(0)

        if op == IR_OP_INPUT:
            var mapped = input_map.get(ins.label)
            if mapped:
                out_id = mapped.value()
            elif ins.result_type == IR_TYPE_BOOL:
                out_id = m.ieq(m.uint(1), m.uint(0))
            elif ins.result_type == IR_TYPE_U32 or ins.result_type == IR_TYPE_I32:
                out_id = m.uint(0)
            else:
                out_id = m.float(0.0)
        elif op == IR_OP_PARAM_F32:
            var pm = param_map.get(Int(ins.const_u32))
            out_id = pm.value() if pm else m.float(0.0)
        elif op == IR_OP_STAGE_INPUT:
            var spv_ty = m.type_vec4 if ins.result_type == IR_TYPE_VEC4 else (
                m.type_vec3 if ins.result_type == IR_TYPE_VEC3 else (
                    m.type_vec2 if ins.result_type == IR_TYPE_VEC2 else (
                        m.type_uint if (ins.result_type == IR_TYPE_U32 or ins.result_type == IR_TYPE_I32) else m.type_float
                    )
                )
            )
            var io = m.add_stage_io(STORAGE_INPUT, spv_ty, Int(ins.const_u32), flat=(spv_ty == m.type_uint))
            var ld = m.fresh()
            emit(m.code, OP_LOAD, spv_ty, ld, io[1])
            out_id = ld
        elif op == IR_OP_STAGE_OUTPUT:
            if ir.stage_meta.stage_kind == IR_STAGE_VERTEX and ins.label == "gl_Position" and ins.result_type == IR_TYPE_VEC4:
                m.write_clip_position(m.extract_f(a, 0), m.extract_f(a, 1), m.extract_f(a, 2), m.extract_f(a, 3))
            else:
                var spv_ty = m.type_vec4 if ins.result_type == IR_TYPE_VEC4 else (
                    m.type_vec3 if ins.result_type == IR_TYPE_VEC3 else (
                        m.type_vec2 if ins.result_type == IR_TYPE_VEC2 else (
                            m.type_uint if (ins.result_type == IR_TYPE_U32 or ins.result_type == IR_TYPE_I32) else m.type_float
                        )
                    )
                )
                var io = m.add_stage_io(STORAGE_OUTPUT, spv_ty, Int(ins.const_u32), flat=(spv_ty == m.type_uint))
                emit(m.code, OP_STORE, io[1], a)
        elif op == IR_OP_CONST_F32:
            out_id = m.float(ins.const_f32)
        elif op == IR_OP_CONST_U32 or op == IR_OP_CONST_I32:
            out_id = m.uint(ins.const_u32)
        elif op == IR_OP_CONST_BOOL:
            out_id = m.ieq(m.uint(1), m.uint(1)) if ins.const_u32 != 0 else m.ieq(m.uint(1), m.uint(0))
        elif op == IR_OP_GLOBAL_ID_X:
            out_id = m.invocation_axis(0)
        elif op == IR_OP_GLOBAL_ID_Y:
            out_id = m.invocation_axis(1)
        elif op == IR_OP_GLOBAL_ID_Z:
            out_id = m.invocation_axis(2)
        elif op == IR_OP_LOCAL_ID_X:
            out_id = m.local_axis(0)
        elif op == IR_OP_LOCAL_ID_Y:
            out_id = m.local_axis(1)
        elif op == IR_OP_WORKGROUP_ID_X:
            out_id = m.workgroup_axis(0)
        elif op == IR_OP_PUSH_U32:
            out_id = m.push_word(Int(ins.const_u32))
        elif op == IR_OP_PUSH_F32:
            out_id = m.push_float(Int(ins.const_u32))
        elif op == IR_OP_STORAGE_LOAD_U32:
            var bh = buf_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if bh != 0:
                out_id = m.load_word(bh, a)
        elif op == IR_OP_STORAGE_LOAD_F32:
            var bh = buf_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if bh != 0:
                out_id = m.load_float(bh, a)
        elif op == IR_OP_STORAGE_STORE_U32:
            var bh = buf_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if bh != 0:
                m.store_word(bh, a, b)
        elif op == IR_OP_STORAGE_STORE_F32:
            var bh = buf_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if bh != 0:
                m.store_float(bh, a, b)
        elif op == IR_OP_ATOMIC_ADD_U32:
            var bh = buf_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if bh != 0:
                out_id = m.atomic_add_word(bh, a, b)
        elif op == IR_OP_LDS_LOAD_U32:
            var lp = lds_ptr_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            var lv = lds_var_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if lv != 0:
                out_id = m.load_workgroup_u32(lp, lv, a)
        elif op == IR_OP_LDS_LOAD_F32:
            var lp = lds_ptr_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            var lv = lds_var_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if lv != 0:
                out_id = m.load_workgroup_f32(lp, lv, a)
        elif op == IR_OP_LDS_STORE_U32:
            var lp = lds_ptr_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            var lv = lds_var_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if lv != 0:
                m.store_workgroup_u32(lp, lv, a, b)
        elif op == IR_OP_LDS_STORE_F32:
            var lp = lds_ptr_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            var lv = lds_var_map.get(Int(ins.const_u32)).or_else(UInt32(0))
            if lv != 0:
                m.store_workgroup_f32(lp, lv, a, b)
        elif op == IR_OP_WORKGROUP_BARRIER:
            m.workgroup_barrier()
        elif op == IR_OP_MEMORY_BARRIER:
            m.memory_barrier(UInt32(max(0, Int(ins.const_f32))), ins.const_u32)
        elif op == IR_OP_SPEC_CONST_BOOL:
            out_id = m.spec_constant_bool(Int(ins.const_f32), ins.const_u32 != 0)
        elif op == IR_OP_SPEC_CONST_U32:
            out_id = m.spec_constant_u32(Int(ins.const_f32), ins.const_u32)
        elif op == IR_OP_VAR_F32:
            out_id = m.fvar(m.float(0.0))
        elif op == IR_OP_VAR_U32:
            out_id = m.uvar(m.uint(0))
        elif op == IR_OP_LOAD_VAR:
            if ins.result_type == IR_TYPE_F32:
                out_id = m.load_f(a)
            else:
                out_id = m.load_u(a)
        elif op == IR_OP_STORE_VAR:
            m.store(a, b)
        elif op == IR_OP_FNEG:
            out_id = m.fneg(a)
        elif op == IR_OP_FADD:
            out_id = m.fadd(a, b)
        elif op == IR_OP_FSUB:
            out_id = m.fsub(a, b)
        elif op == IR_OP_FMUL:
            out_id = m.fmul(a, b)
        elif op == IR_OP_FDIV:
            out_id = m.fdiv(a, b)
        elif op == IR_OP_FMA:
            out_id = m.fma(a, b, c)
        elif op == IR_OP_FABS:
            out_id = m.fabs(a)
        elif op == IR_OP_FLOOR:
            out_id = m.ffloor(a)
        elif op == IR_OP_FRACT:
            out_id = m.fract(a)
        elif op == IR_OP_SIN:
            out_id = m.fsin(a)
        elif op == IR_OP_COS:
            out_id = m.fcos(a)
        elif op == IR_OP_ATAN2:
            out_id = m.fatan2(a, b)
        elif op == IR_OP_POW:
            out_id = m.fpow(a, b)
        elif op == IR_OP_EXP2:
            out_id = m.exp2(a)
        elif op == IR_OP_LOG2:
            out_id = m.log2(a)
        elif op == IR_OP_SQRT:
            out_id = m.fsqrt(a)
        elif op == IR_OP_RSQRT:
            out_id = m.inverse_sqrt(a)
        elif op == IR_OP_FMIN:
            out_id = m.nmin(a, b)
        elif op == IR_OP_FMAX:
            out_id = m.nmax(a, b)
        elif op == IR_OP_FCLAMP:
            out_id = m.nclamp(a, b, c)
        elif op == IR_OP_IADD or op == IR_OP_SADD:
            out_id = m.iadd(a, b)
        elif op == IR_OP_ISUB or op == IR_OP_SSUB:
            out_id = m.isub(a, b)
        elif op == IR_OP_IMUL or op == IR_OP_SMUL:
            out_id = m.imul(a, b)
        elif op == IR_OP_UDIV:
            out_id = m.udiv(a, b)
        elif op == IR_OP_UMOD:
            out_id = m.umod(a, b)
        elif op == IR_OP_BIT_AND:
            out_id = m.bit_and(a, b)
        elif op == IR_OP_BIT_OR:
            out_id = m.bit_or(a, b)
        elif op == IR_OP_BIT_XOR:
            out_id = m.bit_xor(a, b)
        elif op == IR_OP_SHL:
            out_id = m.shl(a, b)
        elif op == IR_OP_SHR:
            out_id = m.shr(a, b)
        elif op == IR_OP_SAR:
            out_id = m.sar(a, b)
        elif op == IR_OP_UMIN:
            out_id = m.umin(a, b)
        elif op == IR_OP_UMAX:
            out_id = m.umax(a, b)
        elif op == IR_OP_U_TO_F:
            out_id = m.float_from_uint(a)
        elif op == IR_OP_S_TO_F:
            out_id = m.float_from_int(a)
        elif op == IR_OP_F_TO_U:
            out_id = m.uint_from_float(a)
        elif op == IR_OP_F_TO_S:
            out_id = m.unary(OP_CONVERT_F_TO_S, m.type_uint, a)
        elif op == IR_OP_BITCAST_F32:
            out_id = m.bitcast_float(a)
        elif op == IR_OP_BITCAST_U32:
            out_id = m.bitcast_uint(a)
        elif op == IR_OP_PACK_F16X2:
            out_id = m.pack_f16x2(a, b)
        elif op == IR_OP_UNPACK_F16X2:
            out_id = m.unpack_half2x16(a)
        elif op == IR_OP_IEQ:
            out_id = m.ieq(a, b)
        elif op == IR_OP_INE:
            out_id = m.ine(a, b)
        elif op == IR_OP_ULT:
            out_id = m.ult(a, b)
        elif op == IR_OP_UGE:
            out_id = m.uge(a, b)
        elif op == IR_OP_SLT:
            out_id = m.binary(_OP_S_LESS_THAN, m.type_bool, a, b)
        elif op == IR_OP_SGE:
            out_id = m.binary(_OP_S_GREATER_THAN_EQUAL, m.type_bool, a, b)
        elif op == IR_OP_FLT:
            out_id = m.flt(a, b)
        elif op == IR_OP_FGT:
            out_id = m.fgt(a, b)
        elif op == IR_OP_FGE:
            out_id = m.fge(a, b)
        elif op == IR_OP_FLE:
            out_id = m.fle(a, b)
        elif op == IR_OP_LOGICAL_AND:
            out_id = m.logical_and(a, b)
        elif op == IR_OP_LOGICAL_OR:
            out_id = m.logical_or(a, b)
        elif op == IR_OP_LOGICAL_NOT:
            out_id = m.logical_not(a)
        elif op == IR_OP_SELECT_F32:
            out_id = m.select_f(a, b, c)
        elif op == IR_OP_SELECT_U32:
            out_id = m.select_u(a, b, c)
        elif op == IR_OP_CONSTRUCT_VEC2:
            out_id = m.vec2(a, b)
        elif op == IR_OP_CONSTRUCT_VEC3:
            out_id = m.vec3(a, b, c)
        elif op == IR_OP_CONSTRUCT_VEC4:
            out_id = m.vec4(a, b, c, d)
        elif op == IR_OP_CONSTRUCT_UVEC2:
            out_id = m.uvec2(a, b)
        elif op == IR_OP_EXTRACT:
            if ins.result_type == IR_TYPE_F32:
                out_id = m.extract_f(a, Int(ins.const_u32))
            else:
                out_id = m.extract_u(a, Int(ins.const_u32))
        elif op == IR_OP_VEC_DOT:
            var ta = type_map.get(Int(ins.a)).or_else(IR_TYPE_VEC3)
            var p0 = m.fmul(m.extract_f(a, 0), m.extract_f(b, 0))
            var p1 = m.fma(m.extract_f(a, 1), m.extract_f(b, 1), p0)
            if ta == IR_TYPE_VEC2:
                out_id = p1
            elif ta == IR_TYPE_VEC4:
                var p2 = m.fma(m.extract_f(a, 2), m.extract_f(b, 2), p1)
                out_id = m.fma(m.extract_f(a, 3), m.extract_f(b, 3), p2)
            else:
                out_id = m.fma(m.extract_f(a, 2), m.extract_f(b, 2), p1)
        elif op == IR_OP_VEC_CROSS:
            var ax = m.extract_f(a, 0); var ay = m.extract_f(a, 1); var az = m.extract_f(a, 2)
            var bx = m.extract_f(b, 0); var by = m.extract_f(b, 1); var bz = m.extract_f(b, 2)
            var cx = m.fsub(m.fmul(ay, bz), m.fmul(az, by))
            var cy = m.fsub(m.fmul(az, bx), m.fmul(ax, bz))
            var cz = m.fsub(m.fmul(ax, by), m.fmul(ay, bx))
            out_id = m.vec3(cx, cy, cz)
        elif op == IR_OP_SAMPLE_LOD:
            if bindless_var != 0 and bindless_ptr_type != 0:
                var max_s = UInt32(max(1, ir.bindless_array_len) - 1)
                var safe_slot = m.umin(a, m.uint(max_s))
                out_id = m.sample_bindless_lod((bindless_var, bindless_ptr_type), safe_slot, b, c)
            else:
                var one = m.float(1.0)
                out_id = m.vec4(one, one, one, one)
        elif op == IR_OP_SAMPLE_GRAD:
            if bindless_var != 0 and bindless_ptr_type != 0:
                var max_s = UInt32(max(1, ir.bindless_array_len) - 1)
                var safe_slot = m.umin(a, m.uint(max_s))
                out_id = m.sample_bindless_grad((bindless_var, bindless_ptr_type), safe_slot, b, c, d)
            else:
                var one = m.float(1.0)
                out_id = m.vec4(one, one, one, one)
        elif op == IR_OP_SAMPLE_2D:
            if bindless_var != 0 and bindless_ptr_type != 0:
                var max_s = UInt32(max(1, ir.bindless_array_len) - 1)
                var slot_u = m.uint(ins.const_u32)
                var safe_slot = m.umin(slot_u, m.uint(max_s))
                out_id = m.sample_bindless_lod((bindless_var, bindless_ptr_type), safe_slot, a, m.float(0.0))
            else:
                var one = m.float(1.0)
                out_id = m.vec4(one, one, one, one)
        elif op == IR_OP_MAT4_CONSTRUCT:
            mat4_cols[Int(ins.result_id)] = StaticTuple[UInt32, 4](a, b, c, d)
            out_id = a
        elif op == IR_OP_MAT4_MUL_VEC4:
            var mc = mat4_cols.get(Int(ins.a))
            if mc:
                out_id = _lower_mat4_mul_vec4_spirv(m, mc.value(), b)
            else:
                out_id = b
        elif op == IR_OP_MAT4_MUL_MAT4:
            var ma = mat4_cols.get(Int(ins.a))
            var mb = mat4_cols.get(Int(ins.b))
            if ma and mb:
                var r0 = _lower_mat4_mul_vec4_spirv(m, ma.value(), mb.value()[0])
                var r1 = _lower_mat4_mul_vec4_spirv(m, ma.value(), mb.value()[1])
                var r2 = _lower_mat4_mul_vec4_spirv(m, ma.value(), mb.value()[2])
                var r3 = _lower_mat4_mul_vec4_spirv(m, ma.value(), mb.value()[3])
                mat4_cols[Int(ins.result_id)] = StaticTuple[UInt32, 4](r0, r1, r2, r3)
                out_id = r0
            else:
                out_id = a
        elif op == IR_OP_IMAGE_LOAD_RGBA:
            var it = img_type_map.get(Int(ins.const_u32))
            var iv = img_var_map.get(Int(ins.const_u32))
            if it and iv:
                out_id = m.image_read((it.value(), iv.value()), a)
            else:
                var z = m.float(0.0)
                out_id = m.vec4(z, z, z, m.float(1.0))
        elif op == IR_OP_IMAGE_STORE_RGBA:
            var it = img_type_map.get(Int(ins.const_u32))
            var iv = img_var_map.get(Int(ins.const_u32))
            if it and iv:
                m.image_write((it.value(), iv.value()), a, b)
        elif op == IR_OP_STAGE_INPUT:
            var mapped = input_map.get(ins.label)
            if mapped:
                out_id = mapped.value()
            else:
                var spv_t = _spirv_type_for_ir(m, ins.result_type)
                var is_flat = ins.result_type == IR_TYPE_U32 or ins.result_type == IR_TYPE_I32
                var io = m.add_stage_io(STORAGE_INPUT, spv_t, Int(ins.const_u32), flat=is_flat)
                out_id = m.fresh()
                emit(m.code, OP_LOAD, spv_t, out_id, io[1])
        elif op == IR_OP_STAGE_OUTPUT:
            if ins.label == "gl_Position" or ins.label == "clip_pos":
                if m.position_out_var != 0:
                    emit(m.code, OP_STORE, m.position_out_var, a)
            else:
                var spv_t = _spirv_type_for_ir(m, ins.result_type)
                var is_flat = ins.result_type == IR_TYPE_U32 or ins.result_type == IR_TYPE_I32
                var io = m.add_stage_io(STORAGE_OUTPUT, spv_t, Int(ins.const_u32), flat=is_flat)
                emit(m.code, OP_STORE, io[1], a)
        elif op == IR_OP_SUBGROUP_ADD_F32:
            out_id = m.subgroup_fadd(a)
        elif op == IR_OP_SUBGROUP_ADD_U32:
            out_id = m.subgroup_iadd(a)
        elif op == IR_OP_SUBGROUP_BALLOT:
            out_id = m.extract_u(m.subgroup_ballot(a), 0)
        elif op == IR_OP_SUBGROUP_ELECT:
            out_id = m.subgroup_elect()
        elif op == IR_OP_RAY_QUERY:
            if m.type_ray_query_khr != 0:
                var tlas_b = Int(ins.const_u32)
                var tv_opt = tlas_map.get(tlas_b)
                var tv: UInt32
                if tv_opt:
                    tv = tv_opt.value()
                elif tlas_var != 0:
                    tv = tlas_var
                else:
                    tv = m.acceleration_structure(tlas_b)
                    tlas_map[tlas_b] = tv
                var rq = m.ray_query_var()
                var rflags = m.uint(5) if (ins.result_type == IR_TYPE_BOOL or ins.label == "occluded") else m.uint(1)
                m.ray_query_init(rq, tv, rflags, m.uint(0xFF), a, c, b, d)
                m.begin_loop()
                m.break_if(m.logical_not(m.ray_query_proceed(rq)))
                m.end_loop()
                var hit = m.ine(m.ray_query_committed_type(rq), m.uint(0))
                if ins.result_type == IR_TYPE_BOOL:
                    out_id = hit
                else:
                    out_id = m.select_f(hit, m.ray_query_committed_t(rq), m.float(-1.0))
            else:
                if ins.result_type == IR_TYPE_BOOL:
                    out_id = m.ieq(m.uint(1), m.uint(0))
                else:
                    out_id = m.float(-1.0)
        elif op == IR_OP_RETURN_IF:
            m.return_if(a)
        elif op == IR_OP_IF_BEGIN:
            m.begin_if(a)
        elif op == IR_OP_ELSE:
            m.begin_else()
        elif op == IR_OP_IF_END:
            m.end_if()
        elif op == IR_OP_LOOP_BEGIN:
            m.begin_loop()
        elif op == IR_OP_BREAK_IF:
            m.break_if(a)
        elif op == IR_OP_CONTINUE_IF:
            m.continue_if(a)
        elif op == IR_OP_LOOP_END:
            m.end_loop()

        if ins.result_id != 0 and out_id != 0:
            id_map[Int(ins.result_id)] = out_id
            type_map[Int(ins.result_id)] = ins.result_type

    var out_map = Dict[String, UInt32]()
    for i in range(len(ir.outputs)):
        var mapped = id_map.get(Int(ir.outputs[i].id))
        if mapped:
            out_map[ir.outputs[i].name] = mapped.value()
    return out_map^


def lower_ir_to_spirv(ir: ShaderIrGraph) -> List[UInt32]:
    """Validates and lowers a target-agnostic `ShaderIrGraph` v2 into a SPIR-V 1.5 binary dispatched by `stage_kind`."""
    var vrep = validate_ir(ir)
    if not vrep.valid:
        return List[UInt32]()

    var exec_model = MODEL_GL_COMPUTE
    if ir.stage_meta.stage_kind == IR_STAGE_VERTEX:
        exec_model = MODEL_VERTEX
    elif ir.stage_meta.stage_kind == IR_STAGE_FRAGMENT:
        exec_model = MODEL_FRAGMENT

    var needs_subgroups = (
        ir.has_op(IR_OP_SUBGROUP_ADD_F32)
        or ir.has_op(IR_OP_SUBGROUP_ADD_U32)
        or ir.has_op(IR_OP_SUBGROUP_BALLOT)
        or ir.has_op(IR_OP_SUBGROUP_ELECT)
    )
    var needs_ray_query = ir.has_op(IR_OP_RAY_QUERY)
    var m = AaaSpirvModule(
        exec_model,
        group_width=max(1, ir.stage_meta.workgroup_x),
        group_height=max(1, ir.stage_meta.workgroup_y),
        push_words=max(0, ir.push_word_count),
        enable_bindless=ir.uses_texture,
        enable_ray_query=needs_ray_query,
        enable_subgroups=needs_subgroups,
    )

    var buf_map = Dict[Int, UInt32]()
    for i in range(len(ir.buffers)):
        var b = ir.buffers[i].binding
        buf_map[b] = m.buffer(b)

    var lds_ptr_map = Dict[Int, UInt32]()
    var lds_var_map = Dict[Int, UInt32]()
    for i in range(len(ir.lds_arrays)):
        ref ld = ir.lds_arrays[i]
        if ld.elem_type == IR_TYPE_F32:
            var p = m.workgroup_array_f32(ld.count)
            lds_ptr_map[Int(ld.id)] = p[0]
            lds_var_map[Int(ld.id)] = p[1]
        else:
            var p = m.workgroup_array_u32(ld.count)
            lds_ptr_map[Int(ld.id)] = p[0]
            lds_var_map[Int(ld.id)] = p[1]

    var bindless_var = UInt32(0)
    var bindless_ptr_type = UInt32(0)
    if ir.uses_texture:
        var bpair = m.bindless_sampled_array_2d(ir.bindless_binding, max(1, ir.bindless_array_len))
        bindless_var = bpair[0]
        bindless_ptr_type = bpair[1]

    var empty_inputs = Dict[String, UInt32]()
    var empty_params = Dict[Int, UInt32]()
    _ = lower_ir_body_into_spirv(
        ir, m, empty_inputs, empty_params, buf_map, lds_ptr_map, lds_var_map, bindless_var, bindless_ptr_type
    )
    return m.finish()
