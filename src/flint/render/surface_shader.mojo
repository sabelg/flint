"""High-Level Inline `SurfaceShader` v2 API (`surface_shader.mojo`).

Compiles pure-Mojo `ShaderDsl` surface shaders directly into:
  1. AAA Deferred VisBuffer compute SPIR-V 1.5 modules (full 16-bit bindless texture
     slots `0..4095`, analytic ray-differential `sample_grad`, typed 16-float
     `ShaderParamBlock`, PBR multi-lobe BSDF, VSM/RT shadows, clustered+LTC lights,
     SH9+RT GI, cubemap+RT reflections, clearcoat, aerial perspective, live hot-swap),
  2. Clean inspectable structured SSA IR (`ShaderIrGraph`),
  3. Direct **WGSL** (`compile_wgsl`) and **GLSL ES 3.00** (`compile_glsl_es300`) with
     zero C++ `shaderc`/`naga`/`Slang` dependencies.
"""
from std.collections import Dict
from std.utils import StaticTuple
from flint.render.spirv import (
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_LOAD,
    OP_STORE,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    AaaSpirvModule,
    emit,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.aaa_bsdf import (
    AAA_MATERIAL_WORDS,
    AAA_MAT_MAX_TEX_ID,
    emit_decode_material_tex_ids,
)
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_PARAM_WORD,
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_CLUSTERS,
    BIND_AAA_DRAW_PAIRS,
    BIND_AAA_GLOBALS,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_VERTICES,
    emit_mat4_mul_dir,
    emit_mat4_mul_point,
)
from flint.render.aaa_visbuffer_shade import (
    AAA_SHADE_CLASS_CUSTOM,
    emit_decode_vertex_ao_spv,
    emit_visbuffer_shade_lighting_and_output,
    emit_visbuffer_shade_preamble,
)
from flint.render.material_graph import SurfaceMaterialOutputs
from flint.render.shader_dsl import (
    AAA_GLOBALS_AUDIO_TELEMETRY_WORD,
    AAA_GLOBALS_SHADER_PARAMS_MASK_WORD,
    AAA_GLOBALS_SHADER_PARAMS_WORD,
    BINDLESS_MAX_SLOTS,
    BINDLESS_TEX_NONE_U16,
    IR_OP_PARAM_F32,
    IR_OP_RAY_QUERY,
    IR_STAGE_SURFACE,
    IR_TYPE_F32,
    SHADER_PARAM_MAX_FLOATS,
    SHADER_PARAM_MAX_SLOTS,
    BindlessTex2D,
    GpuBool,
    GpuF32,
    GpuU32,
    GpuVec2,
    GpuVec3,
    GpuVec4,
    ShaderDsl,
    ShaderIrBuilder,
    ShaderIrGraph,
    ShaderIrOutput,
    ShaderParamBlock,
    clamp_f,
    dot,
    lower_ir_body_into_spirv,
    max_f,
    select_vec3,
    select_vec4,
    sqrt_f,
    validate_ir,
)
from flint.render.shader_transpile import (
    emit_surface_glsl_es300,
    emit_surface_wgsl,
    emit_surface_wpo_glsl_es300,
    emit_surface_wpo_wgsl,
)

comptime SURFACE_SHADING_PBR_STANDARD: Int = 0
comptime SURFACE_SHADING_PBR_MULTILOBE: Int = 1
comptime SURFACE_SHADING_UNLIT: Int = 2


@always_inline
def _unset_f32() -> GpuF32:
    return GpuF32(0, 0)


@always_inline
def _unset_vec3() -> GpuVec3:
    return GpuVec3(0, 0, 0, 0)


@fieldwise_init
struct SurfaceShaderInputs(Copyable, ImplicitlyCopyable, Movable):
    var world_pos: GpuVec3
    var local_pos: GpuVec3
    var normal: GpuVec3
    var uv: GpuVec2
    var view_dir: GpuVec3
    var time: GpuF32
    var color: GpuVec3
    var values: GpuVec3
    var has_texture: GpuBool
    var _texture: BindlessTex2D
    var _slot: GpuU32
    # ShaderDsl v2 inputs (16-bit bindless slots, ray-differential gradients & metadata)
    var ddx_uv: GpuVec2
    var ddy_uv: GpuVec2
    var albedo_tex: GpuU32
    var normal_tex: GpuU32
    var orm_tex: GpuU32
    var detail_tex: GpuU32
    var has_normal_tex: GpuBool
    var has_orm_tex: GpuBool
    var has_detail_tex: GpuBool
    var vertex_ao: GpuF32
    var instance_id: GpuU32
    var material_id: GpuU32
    var camera_pos: GpuVec3
    var _param_ids: StaticTuple[UInt32, SHADER_PARAM_MAX_FLOATS]
    var _instance_param: GpuF32

    def sample_texture(self, uv: GpuVec2, lod: GpuF32) -> GpuVec3:
        """Read this material's 16-bit bindless albedo texture at explicit LOD. Unbound returns white."""
        var white = lod * Float32(0) + Float32(1)
        return select_vec3(
            self.has_texture,
            self._texture.sample_lod(self._slot, uv, lod).xyz(),
            GpuVec3(white, white, white),
        )

    def sample_grad(self, uv: GpuVec2) -> GpuVec3:
        """Read this material's 16-bit bindless albedo texture using exact VisBuffer ray-differential gradients."""
        var white = self.time * Float32(0) + Float32(1)
        return select_vec3(
            self.has_texture,
            self._texture.sample_grad(self._slot, uv, self.ddx_uv, self.ddy_uv).xyz(),
            GpuVec3(white, white, white),
        )

    def sample_grad(self, uv: GpuVec2, ddx: GpuVec2, ddy: GpuVec2) -> GpuVec3:
        """Read this material's 16-bit bindless albedo texture with explicit `ddx`/`ddy` gradients."""
        var white = self.time * Float32(0) + Float32(1)
        return select_vec3(
            self.has_texture,
            self._texture.sample_grad(self._slot, uv, ddx, ddy).xyz(),
            GpuVec3(white, white, white),
        )

    def sample_slot_grad(self, slot: GpuU32, uv: GpuVec2) -> GpuVec4:
        """Samples any 16-bit bindless texture slot (`0..4095`) using analytic ray-differential gradients."""
        var one = self.time * Float32(0) + Float32(1)
        return self._texture.sample_grad_checked(
            slot, uv, self.ddx_uv, self.ddy_uv, GpuVec4(one, one, one, one)
        )

    def sample_slot_grad(self, slot: GpuU32, uv: GpuVec2, ddx: GpuVec2, ddy: GpuVec2) -> GpuVec4:
        """Samples any 16-bit bindless texture slot (`0..4095`) with explicit `ddx`/`ddy` gradients."""
        var one = self.time * Float32(0) + Float32(1)
        return self._texture.sample_grad_checked(
            slot, uv, ddx, ddy, GpuVec4(one, one, one, one)
        )

    def sample_slot_lod(self, slot: GpuU32, uv: GpuVec2, lod: GpuF32) -> GpuVec4:
        """Samples any 16-bit bindless texture slot (`0..4095`) at explicit LOD."""
        var one = lod * Float32(0) + Float32(1)
        return self._texture.sample_lod_checked(
            slot, uv, lod, GpuVec4(one, one, one, one)
        )

    def param_f32(self, slot: Int) -> GpuF32:
        """Reads a pre-bound float from the 16-float `ShaderParamBlock` by slot index `[0..15]`."""
        var clamped = max(0, min(SHADER_PARAM_MAX_FLOATS - 1, slot))
        return GpuF32(self.time.mod_addr, self._param_ids[clamped])

    def param_vec3(self, slot: Int) -> GpuVec3:
        """Reads 3 contiguous floats from the 16-float `ShaderParamBlock` starting at `slot`."""
        var s0 = max(0, min(SHADER_PARAM_MAX_FLOATS - 3, slot))
        return GpuVec3(
            self.time.mod_addr,
            self._param_ids[s0],
            self._param_ids[s0 + 1],
            self._param_ids[s0 + 2],
        )

    def param_color(self, slot: Int) -> GpuVec3:
        """Reads an RGB color (3 contiguous floats) from the 16-float `ShaderParamBlock`."""
        return self.param_vec3(slot)

    def instance_param_f32(self) -> GpuF32:
        """Reads the per-instance `Float32` payload (`b_instances[inst_id * 40 + 19]`, e.g. CDLOD morph factor)."""
        if self._instance_param.mod_addr != 0:
            return self._instance_param
        return self.time * Float32(0.0)


struct SurfaceShaderOutputs(Copyable, ImplicitlyCopyable, Movable):
    var base_color: GpuVec3
    var normal_ts: GpuVec3
    var roughness: GpuF32
    var metallic: GpuF32
    var emissive: GpuVec3
    var opacity: GpuF32
    var clearcoat: GpuF32
    var clearcoat_roughness: GpuF32
    var world_pos_offset: GpuVec3

    def __init__(
        out self,
        base_color: GpuVec3 = _unset_vec3(),
        normal_ts: GpuVec3 = _unset_vec3(),
        roughness: GpuF32 = _unset_f32(),
        metallic: GpuF32 = _unset_f32(),
        emissive: GpuVec3 = _unset_vec3(),
        opacity: GpuF32 = _unset_f32(),
        clearcoat: GpuF32 = _unset_f32(),
        clearcoat_roughness: GpuF32 = _unset_f32(),
        world_pos_offset: GpuVec3 = _unset_vec3(),
    ):
        self.base_color = base_color
        self.normal_ts = normal_ts
        self.roughness = roughness
        self.metallic = metallic
        self.emissive = emissive
        self.opacity = opacity
        self.clearcoat = clearcoat
        self.clearcoat_roughness = clearcoat_roughness
        self.world_pos_offset = world_pos_offset

    def to_material_outputs(self, mut dsl: ShaderDsl) -> SurfaceMaterialOutputs:
        var bc = self.base_color if self.base_color.mod_addr != 0 else dsl.vec3_const(0.8, 0.8, 0.8)
        var n_ts = self.normal_ts if self.normal_ts.mod_addr != 0 else dsl.vec3_const(0.0, 0.0, 1.0)
        var rgh = self.roughness if self.roughness.mod_addr != 0 else dsl.f32(0.5)
        var met = self.metallic if self.metallic.mod_addr != 0 else dsl.f32(0.0)
        var em = self.emissive if self.emissive.mod_addr != 0 else dsl.vec3_const(0.0, 0.0, 0.0)
        var op = self.opacity if self.opacity.mod_addr != 0 else dsl.f32(1.0)
        var cc = self.clearcoat if self.clearcoat.mod_addr != 0 else dsl.f32(0.0)
        var cc_r = self.clearcoat_roughness if self.clearcoat_roughness.mod_addr != 0 else dsl.f32(0.1)
        var wpo = self.world_pos_offset if self.world_pos_offset.mod_addr != 0 else dsl.vec3_const(0.0, 0.0, 0.0)
        return SurfaceMaterialOutputs(bc, n_ts, rgh, met, em, op, cc, cc_r, wpo)


comptime SurfaceShaderEvalFn = def(mut ShaderDsl, SurfaceShaderInputs) thin -> SurfaceShaderOutputs
comptime SurfaceShaderMatEvalFn = def(mut ShaderDsl, SurfaceShaderInputs) thin -> SurfaceMaterialOutputs


def _fallback_eval_fn(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(base_color=dsl.vec3_const(0.8, 0.8, 0.8))


def _fallback_mat_eval_fn(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceMaterialOutputs:
    return SurfaceMaterialOutputs(
        dsl.vec3_const(0.8, 0.8, 0.8),
        dsl.vec3_const(0.0, 0.0, 1.0),
        dsl.f32(0.5),
        dsl.f32(0.0),
        dsl.vec3_const(0.0, 0.0, 0.0),
        dsl.f32(1.0),
        dsl.f32(0.0),
        dsl.f32(0.1),
        dsl.vec3_const(0.0, 0.0, 0.0),
    )


comptime SurfaceShaderIrEvalFn = def(mut ShaderIrBuilder) thin -> None


def _fallback_ir_eval_fn(mut b: ShaderIrBuilder):
    var c = b.const_f32(0.8)
    b.surface_output("base_color.x", c)
    b.surface_output("base_color.y", c)
    b.surface_output("base_color.z", c)


def _gate_validated_spirv(var spv: List[UInt32]) -> List[UInt32]:
    """Internal SPIR-V 1.5 structural/type/SSA-dominance gate for all `SurfaceShader.compile_spirv*`
    entry points (#004): refuses to return unvalidated words."""
    if len(spv) == 0 or not validate_spirv_module(spv).valid:
        return List[UInt32]()
    return spv^


def _compile_visbuffer_sanitize_ir() -> ShaderIrGraph:
    """Pure `ShaderDsl(ir_only=True)` VisBuffer surface output sanitization stage (#004):
    clamps base_color/roughness/metallic/clearcoat/emissive/WPO and safely normalizes `normal_ts`
    with `(0, 0, 1)` zero-length fallback, replacing legacy `ir_only=False` + `raw_module()` escapes."""
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=0,
        enable_bindless=False,
        ir_only=True,
    )
    var bc_r = clamp_f(dsl.declare_ir_input_f32("raw_bc.x"), Float32(0.0), Float32(1.0))
    var bc_g = clamp_f(dsl.declare_ir_input_f32("raw_bc.y"), Float32(0.0), Float32(1.0))
    var bc_b = clamp_f(dsl.declare_ir_input_f32("raw_bc.z"), Float32(0.0), Float32(1.0))
    var rgh_c = clamp_f(dsl.declare_ir_input_f32("raw_rgh"), Float32(0.04), Float32(1.0))
    var met_c = clamp_f(dsl.declare_ir_input_f32("raw_met"), Float32(0.0), Float32(1.0))
    var cc_c = clamp_f(dsl.declare_ir_input_f32("raw_cc"), Float32(0.0), Float32(1.0))
    var cc_r_c = clamp_f(dsl.declare_ir_input_f32("raw_ccr"), Float32(0.04), Float32(1.0))
    var em_r = max_f(dsl.declare_ir_input_f32("raw_em.x"), Float32(0.0))
    var em_g = max_f(dsl.declare_ir_input_f32("raw_em.y"), Float32(0.0))
    var em_b = max_f(dsl.declare_ir_input_f32("raw_em.z"), Float32(0.0))

    var raw_nts = dsl.vec3(
        dsl.declare_ir_input_f32("raw_nts.x"),
        dsl.declare_ir_input_f32("raw_nts.y"),
        dsl.declare_ir_input_f32("raw_nts.z"),
    )
    var n_len2 = dot(raw_nts, raw_nts)
    var n_is_zero = n_len2.lt(Float32(1e-6))
    var inv_n = Float32(1.0) / sqrt_f(max_f(n_len2, Float32(1e-6)))
    var safe_nts = select_vec3(
        n_is_zero,
        dsl.vec3_const(0.0, 0.0, 1.0),
        raw_nts * inv_n,
    )

    var wpo_x = clamp_f(dsl.declare_ir_input_f32("raw_wpo.x"), Float32(-1000.0), Float32(1000.0))
    var wpo_y = clamp_f(dsl.declare_ir_input_f32("raw_wpo.y"), Float32(-1000.0), Float32(1000.0))
    var wpo_z = clamp_f(dsl.declare_ir_input_f32("raw_wpo.z"), Float32(-1000.0), Float32(1000.0))

    var outs = List[ShaderIrOutput]()
    outs.append(ShaderIrOutput("bc.x", bc_r.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("bc.y", bc_g.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("bc.z", bc_b.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("rgh", rgh_c.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("met", met_c.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("cc", cc_c.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("ccr", cc_r_c.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("em.x", em_r.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("em.y", em_g.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("em.z", em_b.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("nts.x", safe_nts.x().id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("nts.y", safe_nts.y().id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("nts.z", safe_nts.z().id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("wpo.x", wpo_x.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("wpo.y", wpo_y.id, IR_TYPE_F32))
    outs.append(ShaderIrOutput("wpo.z", wpo_z.id, IR_TYPE_F32))
    var ir = dsl.build_ir("visbuffer_surface_sanitize", outs)
    _ = ir.optimize_ir()
    return ir^


def _bind_live_surface_params_spirv(
    mut m: AaaSpirvModule,
    b_globals: UInt32,
    shader_slot_id: UInt32,
    params: ShaderParamBlock,
    ir: ShaderIrGraph,
) -> Dict[Int, UInt32]:
    """Binds live `ShaderParamBlock` slots from `BIND_AAA_GLOBALS` (with static default fallback)
    strictly for `IR_OP_PARAM_F32` slots referenced in `ir` (#004)."""
    var param_map = Dict[Int, UInt32]()
    var needed = List[Int]()
    var seen = Dict[Int, Bool]()
    for i in range(len(ir.insts)):
        if ir.insts[i].op == IR_OP_PARAM_F32:
            var slot = max(0, min(SHADER_PARAM_MAX_FLOATS - 1, Int(ir.insts[i].const_u32)))
            if not seen.get(slot):
                seen[slot] = True
                needed.append(slot)
    if len(needed) == 0:
        return param_map^
    var slot_masked = m.bit_and(shader_slot_id, m.uint(UInt32(SHADER_PARAM_MAX_SLOTS - 1)))
    var mask_word = m.load_word(b_globals, m.uint(UInt32(AAA_GLOBALS_SHADER_PARAMS_MASK_WORD)))
    var live_cond = m.ine(m.bit_and(mask_word, m.shl(m.uint(1), slot_masked)), m.uint(0))
    var param_base = m.iadd(
        m.uint(UInt32(AAA_GLOBALS_SHADER_PARAMS_WORD)),
        m.imul(slot_masked, m.uint(UInt32(SHADER_PARAM_MAX_FLOATS))),
    )
    for k in range(len(needed)):
        var slot = needed[k]
        var live_p = m.load_float(b_globals, m.iadd(param_base, m.uint(UInt32(slot))))
        param_map[slot] = m.select_f(live_cond, live_p, m.float(params.values[slot]))
    return param_map^


struct SurfaceShader(Copyable, Movable):
    """Pure-Mojo custom surface shader compiled to SPIR-V 1.5, SSA IR, WGSL, and GLSL ES 3.00."""
    var name: String
    var _eval_fn: SurfaceShaderEvalFn
    var _mat_eval_fn: SurfaceShaderMatEvalFn
    var _ir_eval_fn: SurfaceShaderIrEvalFn
    var _uses_mat_outputs: Bool
    var _uses_direct_ir: Bool
    var shading_model: Int
    var params: ShaderParamBlock

    def __init__(
        out self,
        name: String,
        eval_fn: SurfaceShaderEvalFn,
        shading_model: Int = SURFACE_SHADING_PBR_STANDARD,
    ):
        self.name = name
        self._eval_fn = eval_fn
        self._mat_eval_fn = _fallback_mat_eval_fn
        self._ir_eval_fn = _fallback_ir_eval_fn
        self._uses_mat_outputs = False
        self._uses_direct_ir = False
        self.shading_model = shading_model
        self.params = ShaderParamBlock()

    def __init__(
        out self,
        name: String,
        eval_fn: SurfaceShaderMatEvalFn,
        shading_model: Int = SURFACE_SHADING_PBR_STANDARD,
    ):
        self.name = name
        self._eval_fn = _fallback_eval_fn
        self._mat_eval_fn = eval_fn
        self._ir_eval_fn = _fallback_ir_eval_fn
        self._uses_mat_outputs = True
        self._uses_direct_ir = False
        self.shading_model = shading_model
        self.params = ShaderParamBlock()

    @staticmethod
    def from_ir_builder(
        name: String,
        ir_eval_fn: SurfaceShaderIrEvalFn,
        shading_model: Int = SURFACE_SHADING_PBR_STANDARD,
    ) -> Self:
        """Creates a `SurfaceShader` authored directly into `ShaderIrGraph` v2 without SPIR-V reverse-lifting."""
        var s = SurfaceShader(name, _fallback_eval_fn, shading_model)
        s._ir_eval_fn = ir_eval_fn
        s._uses_direct_ir = True
        return s^

    def with_params(self, params: ShaderParamBlock) -> Self:
        var out = self.copy()
        out.params = params.copy()
        return out^

    def compile_spirv(
        self,
        enable_ray_query: Bool = False,
        use_tile_list: Bool = True,
    ) -> List[UInt32]:
        """Compiles this `SurfaceShader` strictly through the unified `ShaderDsl(ir_only=True)` +
        `ShaderIrGraph` v2 optimizer & validator (const-fold, CSE, DCE, SSA/binding validation,
        IR-native output sanitization, zero `ir_only=False` / `raw_module()` escapes) into a
        `validate_spirv_module`-gated VisBuffer SPIR-V 1.5 compute module (#004/#016)."""
        var ir = self.compile_ir(optimize=True)
        var vrep = validate_ir(ir)
        var use_rq = enable_ray_query or ir.has_op(IR_OP_RAY_QUERY)
        if not vrep.valid:
            return List[UInt32]()

        var sanitize_ir = _compile_visbuffer_sanitize_ir()
        if not validate_ir(sanitize_ir).valid:
            return List[UInt32]()

        var mod = AaaSpirvModule(
            MODEL_GL_COMPUTE,
            group_width=8,
            group_height=8,
            push_words=AAA_PUSH_WORDS,
            enable_bindless=True,
            enable_ray_query=use_rq,
        )
        var pre = emit_visbuffer_shade_preamble(
            mod,
            use_rq,
            AAA_SHADE_CLASS_CUSTOM,
            use_tile_list=use_tile_list,
            custom_shader_push_check=True,
        )
        var shader_slot_id = mod.push_word(9)

        # Sole IR-first lowering path: bind only live inputs & live params from the optimized IR!
        var live_in = Dict[String, Bool]()
        for i in range(len(ir.inputs)):
            live_in[ir.inputs[i].name] = True

        var param_map = _bind_live_surface_params_spirv(
            mod, pre.b_globals, shader_slot_id, self.params, ir
        )

        var input_map = Dict[String, UInt32]()
        input_map["world_pos.x"] = pre.wx
        input_map["world_pos.y"] = pre.wy
        input_map["world_pos.z"] = pre.wz
        input_map["local_pos.x"] = pre.cur_loc_x
        input_map["local_pos.y"] = pre.cur_loc_y
        input_map["local_pos.z"] = pre.cur_loc_z
        input_map["normal.x"] = pre.wn_geom[0]
        input_map["normal.y"] = pre.wn_geom[1]
        input_map["normal.z"] = pre.wn_geom[2]
        input_map["uv.x"] = pre.uv_u
        input_map["uv.y"] = pre.uv_v
        input_map["ddx_uv.x"] = pre.ddx_u
        input_map["ddx_uv.y"] = pre.ddx_v
        input_map["ddy_uv.x"] = pre.ddy_u
        input_map["ddy_uv.y"] = pre.ddy_v
        input_map["view_dir.x"] = pre.vx
        input_map["view_dir.y"] = pre.vy
        input_map["view_dir.z"] = pre.vz
        input_map["time"] = pre.time_sec
        input_map["vertex_ao"] = pre.vtx_ao
        input_map["instance_id"] = pre.inst_id
        input_map["material_id"] = pre.mat_id
        if live_in.get("instance_param"):
            var ip_off = mod.iadd(
                mod.imul(pre.inst_id, mod.uint(UInt32(AAA_INSTANCE_WORDS))),
                mod.uint(UInt32(AAA_INSTANCE_PARAM_WORD)),
            )
            input_map["instance_param"] = mod.load_float(pre.b_instances, ip_off)

        var need_mat = (
            live_in.get("color.x") or live_in.get("color.y") or live_in.get("color.z")
            or live_in.get("values.x") or live_in.get("values.y") or live_in.get("values.z")
            or live_in.get("has_texture") or live_in.get("has_normal_tex")
            or live_in.get("has_orm_tex") or live_in.get("has_detail_tex")
            or live_in.get("albedo_tex") or live_in.get("normal_tex")
            or live_in.get("orm_tex") or live_in.get("detail_tex")
        )
        if need_mat:
            var mb = mod.imul(pre.mat_id, mod.uint(UInt32(AAA_MATERIAL_WORDS)))
            if live_in.get("color.x") or live_in.get("color.y") or live_in.get("color.z"):
                input_map["color.x"] = mod.load_float(pre.b_materials, mb)
                input_map["color.y"] = mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(1)))
                input_map["color.z"] = mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(2)))
            if live_in.get("values.x") or live_in.get("values.y") or live_in.get("values.z"):
                input_map["values.x"] = mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(16)))
                input_map["values.y"] = mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(17)))
                input_map["values.z"] = mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(18)))
            if (
                live_in.get("has_texture") or live_in.get("has_normal_tex")
                or live_in.get("has_orm_tex") or live_in.get("has_detail_tex")
                or live_in.get("albedo_tex") or live_in.get("normal_tex")
                or live_in.get("orm_tex") or live_in.get("detail_tex")
            ):
                var tex_ids = emit_decode_material_tex_ids(mod, pre.b_materials, mb)
                var max_tex_u = mod.uint(UInt32(AAA_MAT_MAX_TEX_ID))
                input_map["has_texture"] = mod.ult(tex_ids[0], max_tex_u)
                input_map["has_normal_tex"] = mod.ult(tex_ids[1], max_tex_u)
                input_map["has_orm_tex"] = mod.ult(tex_ids[2], max_tex_u)
                input_map["has_detail_tex"] = mod.ult(tex_ids[3], max_tex_u)
                input_map["albedo_tex"] = tex_ids[0]
                input_map["normal_tex"] = tex_ids[1]
                input_map["orm_tex"] = tex_ids[2]
                input_map["detail_tex"] = tex_ids[3]

        if live_in.get("camera_pos.x") or live_in.get("camera_pos.y") or live_in.get("camera_pos.z"):
            input_map["camera_pos.x"] = mod.load_float(pre.b_globals, mod.uint(32))
            input_map["camera_pos.y"] = mod.load_float(pre.b_globals, mod.uint(33))
            input_map["camera_pos.z"] = mod.load_float(pre.b_globals, mod.uint(34))

        for ai in range(16):
            var aname = "u_audio_" + String(ai)
            if live_in.get(aname):
                input_map[aname] = mod.load_float(
                    pre.b_globals, mod.uint(UInt32(AAA_GLOBALS_AUDIO_TELEMETRY_WORD + ai))
                )

        var empty_bufs = Dict[Int, UInt32]()
        var empty_lds_p = Dict[Int, UInt32]()
        var empty_lds_v = Dict[Int, UInt32]()
        var out_map = lower_ir_body_into_spirv(
            ir,
            mod,
            input_map,
            param_map,
            empty_bufs,
            empty_lds_p,
            empty_lds_v,
            pre.bindless_arr[0],
            pre.bindless_arr[1],
            pre.tlas_var,
        )

        # Lower IR-native `ShaderDsl(ir_only=True)` sanitization & normal normalization stage (#004)
        var san_in = Dict[String, UInt32]()
        san_in["raw_bc.x"] = out_map.get("base_color.x").or_else(mod.float(0.8))
        san_in["raw_bc.y"] = out_map.get("base_color.y").or_else(mod.float(0.8))
        san_in["raw_bc.z"] = out_map.get("base_color.z").or_else(mod.float(0.8))
        san_in["raw_nts.x"] = out_map.get("normal_ts.x").or_else(mod.float(0.0))
        san_in["raw_nts.y"] = out_map.get("normal_ts.y").or_else(mod.float(0.0))
        san_in["raw_nts.z"] = out_map.get("normal_ts.z").or_else(mod.float(1.0))
        san_in["raw_rgh"] = out_map.get("roughness").or_else(mod.float(0.5))
        san_in["raw_met"] = out_map.get("metallic").or_else(mod.float(0.0))
        san_in["raw_em.x"] = out_map.get("emissive.x").or_else(mod.float(0.0))
        san_in["raw_em.y"] = out_map.get("emissive.y").or_else(mod.float(0.0))
        san_in["raw_em.z"] = out_map.get("emissive.z").or_else(mod.float(0.0))
        san_in["raw_cc"] = out_map.get("clearcoat").or_else(mod.float(0.0))
        san_in["raw_ccr"] = out_map.get("clearcoat_roughness").or_else(mod.float(0.1))
        san_in["raw_wpo.x"] = out_map.get("world_pos_offset.x").or_else(mod.float(0.0))
        san_in["raw_wpo.y"] = out_map.get("world_pos_offset.y").or_else(mod.float(0.0))
        san_in["raw_wpo.z"] = out_map.get("world_pos_offset.z").or_else(mod.float(0.0))
        var empty_params = Dict[Int, UInt32]()
        var san_out = lower_ir_body_into_spirv(
            sanitize_ir,
            mod,
            san_in,
            empty_params,
            empty_bufs,
            empty_lds_p,
            empty_lds_v,
        )

        var bc_r_id = san_out.get("bc.x").or_else(mod.float(0.8))
        var bc_g_id = san_out.get("bc.y").or_else(mod.float(0.8))
        var bc_b_id = san_out.get("bc.z").or_else(mod.float(0.8))
        var rgh_id = san_out.get("rgh").or_else(mod.float(0.5))
        var met_id = san_out.get("met").or_else(mod.float(0.0))
        var cc_id = san_out.get("cc").or_else(mod.float(0.0))
        var ccr_id = san_out.get("ccr").or_else(mod.float(0.1))
        var em_r_id = san_out.get("em.x").or_else(mod.float(0.0))
        var em_g_id = san_out.get("em.y").or_else(mod.float(0.0))
        var em_b_id = san_out.get("em.z").or_else(mod.float(0.0))
        var nts_x_id = san_out.get("nts.x").or_else(mod.float(0.0))
        var nts_y_id = san_out.get("nts.y").or_else(mod.float(0.0))
        var nts_z_id = san_out.get("nts.z").or_else(mod.float(1.0))
        var wpo_x_id = san_out.get("wpo.x").or_else(mod.float(0.0))
        var wpo_y_id = san_out.get("wpo.y").or_else(mod.float(0.0))
        var wpo_z_id = san_out.get("wpo.z").or_else(mod.float(0.0))

        var eff_wx = mod.fadd(pre.wx, wpo_x_id)
        var eff_wy = mod.fadd(pre.wy, wpo_y_id)
        var eff_wz = mod.fadd(pre.wz, wpo_z_id)

        if self.shading_model == SURFACE_SHADING_UNLIT:
            var out_r = mod.fadd(bc_r_id, em_r_id)
            var out_g = mod.fadd(bc_g_id, em_g_id)
            var out_b = mod.fadd(bc_b_id, em_b_id)
            mod.store_float(pre.b_hdr, pre.out_pix_base, out_r)
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(1)), out_g)
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(2)), out_b)
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(3)), pre.z_lin)
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(4)), pre.vel_u)
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(5)), pre.vel_v)
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(6)), pre.wn_geom[0])
            mod.store_float(pre.b_hdr, mod.iadd(pre.out_pix_base, mod.uint(7)), pre.wn_geom[1])
            return _gate_validated_spirv(mod.finish())

        var alb_r_v = mod.fvar(bc_r_id)
        var alb_g_v = mod.fvar(bc_g_id)
        var alb_b_v = mod.fvar(bc_b_id)
        var spec_fac_v = mod.fvar(mod.float(1.0))
        var rough_v = mod.fvar(rgh_id)
        var metal_v = mod.fvar(met_id)
        var ccoat_r_v = mod.fvar(ccr_id)
        var em_r_v = mod.fvar(em_r_id)
        var em_g_v = mod.fvar(em_g_id)
        var em_b_v = mod.fvar(em_b_id)
        var tn_x_v = mod.fvar(nts_x_id)
        var tn_y_v = mod.fvar(nts_y_id)
        var tn_z_v = mod.fvar(nts_z_id)
        var mat_ao_v = mod.fvar(pre.vtx_ao)
        var road_paint_orm_v = mod.fvar(mod.float(-1.0))

        var zero_f = mod.float(0.0)
        var one_f = mod.float(1.0)
        var false_b = mod.ieq(mod.uint(1), mod.uint(0))
        var multilobe = self.shading_model == SURFACE_SHADING_PBR_MULTILOBE

        emit_visbuffer_shade_lighting_and_output(
            mod,
            pre,
            eff_wx,
            eff_wy,
            eff_wz,
            alb_r_v,
            alb_g_v,
            alb_b_v,
            spec_fac_v,
            rough_v,
            metal_v,
            cc_id,
            ccoat_r_v,
            em_r_v,
            em_g_v,
            em_b_v,
            one_f,
            zero_f,
            zero_f,
            mod.float(380.0),
            mod.float(1.65),
            zero_f,
            zero_f,
            zero_f,
            mod.float(0.5),
            zero_f,
            zero_f,
            zero_f,
            tn_x_v,
            tn_y_v,
            tn_z_v,
            mat_ao_v,
            false_b,
            road_paint_orm_v,
            false_b,
            mod.uint(0x3F),
            enable_ray_query=use_rq,
            is_all=False,
            emit_clearcoat=True,
            emit_iridescence=multilobe,
            emit_sheen=multilobe,
            emit_sss=multilobe,
            emit_wetness=False,
            emit_parallax=False,
        )
        return _gate_validated_spirv(mod.finish())

    def compile_ir(self, optimize: Bool = True) -> ShaderIrGraph:
        """Captures this `SurfaceShader` into clean, optimized `ShaderIrGraph` v2 without dead input/param bloat.
        When authored via `SurfaceShader.from_ir_builder()`, builds `ShaderIrGraph` v2 directly without `extract_ssa_ir()`."""
        if self._uses_direct_ir:
            var b = ShaderDsl.direct_ir_builder(self.name, IR_STAGE_SURFACE)
            b.graph.params = self.params.copy()
            b.graph.stage_meta.shading_model = self.shading_model
            self._ir_eval_fn(b)
            # Detect WPO outputs automatically
            for oi in range(len(b.graph.outputs)):
                if (
                    b.graph.outputs[oi].name == "world_pos_offset.x"
                    or b.graph.outputs[oi].name == "world_pos_offset.y"
                    or b.graph.outputs[oi].name == "world_pos_offset.z"
                ):
                    b.graph.uses_wpo = True
                    break
            return b.build(optimize=optimize)

        var dsl = ShaderDsl(
            MODEL_GL_COMPUTE,
            group_width=8,
            group_height=8,
            push_words=0,
            enable_bindless=True,
            ir_only=True,
        )
        dsl.configure_ir_param_capture(self.params)
        var bindless = dsl.bindless_tex2d(0, AAA_MAX_BINDLESS)

        var wx = dsl.declare_ir_input_f32("world_pos.x")
        var wy = dsl.declare_ir_input_f32("world_pos.y")
        var wz = dsl.declare_ir_input_f32("world_pos.z")
        var lx = dsl.declare_ir_input_f32("local_pos.x")
        var ly = dsl.declare_ir_input_f32("local_pos.y")
        var lz = dsl.declare_ir_input_f32("local_pos.z")
        var nx = dsl.declare_ir_input_f32("normal.x")
        var ny = dsl.declare_ir_input_f32("normal.y")
        var nz = dsl.declare_ir_input_f32("normal.z")
        var uv_u = dsl.declare_ir_input_f32("uv.x")
        var uv_v = dsl.declare_ir_input_f32("uv.y")
        var ddx_u = dsl.declare_ir_input_f32("ddx_uv.x")
        var ddx_v = dsl.declare_ir_input_f32("ddx_uv.y")
        var ddy_u = dsl.declare_ir_input_f32("ddy_uv.x")
        var ddy_v = dsl.declare_ir_input_f32("ddy_uv.y")
        var vx = dsl.declare_ir_input_f32("view_dir.x")
        var vy = dsl.declare_ir_input_f32("view_dir.y")
        var vz = dsl.declare_ir_input_f32("view_dir.z")
        var t_sec = dsl.declare_ir_input_f32("time")
        var cr = dsl.declare_ir_input_f32("color.x")
        var cg = dsl.declare_ir_input_f32("color.y")
        var cb = dsl.declare_ir_input_f32("color.z")
        var val_x = dsl.declare_ir_input_f32("values.x")
        var val_y = dsl.declare_ir_input_f32("values.y")
        var val_z = dsl.declare_ir_input_f32("values.z")
        var has_tex = dsl.declare_ir_input_bool("has_texture")
        var has_nrm = dsl.declare_ir_input_bool("has_normal_tex")
        var has_orm = dsl.declare_ir_input_bool("has_orm_tex")
        var has_det = dsl.declare_ir_input_bool("has_detail_tex")
        var alb_slot = dsl.declare_ir_input_u32("albedo_tex")
        var nrm_slot = dsl.declare_ir_input_u32("normal_tex")
        var orm_slot = dsl.declare_ir_input_u32("orm_tex")
        var det_slot = dsl.declare_ir_input_u32("detail_tex")
        var vtx_ao = dsl.declare_ir_input_f32("vertex_ao")
        var inst_id = dsl.declare_ir_input_u32("instance_id")
        var inst_param = dsl.declare_ir_input_f32("instance_param")
        var mat_id = dsl.declare_ir_input_u32("material_id")
        var cam_x = dsl.declare_ir_input_f32("camera_pos.x")
        var cam_y = dsl.declare_ir_input_f32("camera_pos.y")
        var cam_z = dsl.declare_ir_input_f32("camera_pos.z")

        var param_ids = StaticTuple[UInt32, SHADER_PARAM_MAX_FLOATS](0)
        for p_i in range(SHADER_PARAM_MAX_FLOATS):
            var pv = dsl._emit_param_slot_f32(p_i, self.params.values[p_i], "param_" + String(p_i))
            param_ids[p_i] = pv.id

        var inp = SurfaceShaderInputs(
            world_pos=GpuVec3(wx, wy, wz),
            local_pos=GpuVec3(lx, ly, lz),
            normal=GpuVec3(nx, ny, nz),
            uv=GpuVec2(uv_u, uv_v),
            view_dir=GpuVec3(vx, vy, vz),
            time=t_sec,
            color=GpuVec3(cr, cg, cb),
            values=GpuVec3(val_x, val_y, val_z),
            has_texture=has_tex,
            _texture=bindless,
            _slot=alb_slot,
            ddx_uv=GpuVec2(ddx_u, ddx_v),
            ddy_uv=GpuVec2(ddy_u, ddy_v),
            albedo_tex=alb_slot,
            normal_tex=nrm_slot,
            orm_tex=orm_slot,
            detail_tex=det_slot,
            has_normal_tex=has_nrm,
            has_orm_tex=has_orm,
            has_detail_tex=has_det,
            vertex_ao=vtx_ao,
            instance_id=inst_id,
            material_id=mat_id,
            camera_pos=GpuVec3(cam_x, cam_y, cam_z),
            _param_ids=param_ids,
            _instance_param=inst_param,
        )

        var raw_has_wpo: Bool
        var mat_out: SurfaceMaterialOutputs
        if self._uses_mat_outputs:
            mat_out = self._mat_eval_fn(dsl, inp)
            raw_has_wpo = True
        else:
            var out_s = self._eval_fn(dsl, inp)
            raw_has_wpo = out_s.world_pos_offset.mod_addr != 0
            mat_out = out_s.to_material_outputs(dsl)

        var outs = List[ShaderIrOutput]()
        outs.append(ShaderIrOutput("base_color.x", mat_out.base_color.x_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("base_color.y", mat_out.base_color.y_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("base_color.z", mat_out.base_color.z_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("normal_ts.x", mat_out.normal_ts.x_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("normal_ts.y", mat_out.normal_ts.y_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("normal_ts.z", mat_out.normal_ts.z_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("roughness", mat_out.roughness.id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("metallic", mat_out.metallic.id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("emissive.x", mat_out.emissive.x_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("emissive.y", mat_out.emissive.y_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("emissive.z", mat_out.emissive.z_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("opacity", mat_out.opacity.id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("clearcoat", mat_out.clearcoat.id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("clearcoat_roughness", mat_out.clearcoat_roughness.id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("world_pos_offset.x", mat_out.world_pos_offset.x_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("world_pos_offset.y", mat_out.world_pos_offset.y_id, IR_TYPE_F32))
        outs.append(ShaderIrOutput("world_pos_offset.z", mat_out.world_pos_offset.z_id, IR_TYPE_F32))

        var ir = dsl.build_ir(self.name, outs)
        ir.uses_wpo = raw_has_wpo
        ir.stage_meta.shading_model = self.shading_model
        if optimize:
            _ = ir.optimize_ir()
        else:
            ir.rebuild_blocks()
        return ir^

    def extract_params(self) -> ShaderParamBlock:
        """Extracts all typed parameters declared by this shader for `TweakPanel` & MCP reflection."""
        var ir = self.compile_ir()
        return ir.params.copy()

    def compile_wgsl(self) -> String:
        """Compiles this `SurfaceShader` directly to WGSL with zero external C++ compilers."""
        var ir = self.compile_ir()
        return emit_surface_wgsl(ir)

    def compile_glsl_es300(
        self, include_version_header: Bool = True, emit_struct_defs: Bool = True
    ) -> String:
        """Compiles this `SurfaceShader` directly to GLSL ES 3.00 with zero external C++ compilers."""
        var ir = self.compile_ir()
        return emit_surface_glsl_es300(
            ir,
            include_version_header=include_version_header,
            emit_struct_defs=emit_struct_defs,
        )

    def compile_wpo_wgsl(self) -> String:
        """Compiles a dead-output-sliced vertex WPO WGSL helper from this `SurfaceShader`."""
        var ir = self.compile_ir()
        return emit_surface_wpo_wgsl(ir)

    def compile_wpo_glsl_es300(
        self, include_version_header: Bool = True, emit_struct_defs: Bool = True
    ) -> String:
        """Compiles a dead-output-sliced vertex WPO GLSL ES 3.00 helper from this `SurfaceShader`."""
        var ir = self.compile_ir()
        return emit_surface_wpo_glsl_es300(
            ir,
            include_version_header=include_version_header,
            emit_struct_defs=emit_struct_defs,
        )

    def compile_spirv_wpo_vis_vertex(self) -> List[UInt32]:
        """Lowers the dead-output-sliced `slice_wpo()` graph directly into a VisBuffer64 `MODEL_VERTEX`
        SPIR-V 1.5 shader matching `visbuffer_fragment_shader`'s exact ABI (`flat uvec2 out_vis` at loc 0,
        zero Vulkan vertex attribute inputs, pulling from 48 B `BIND_AAA_VERTICES`, decoding `vertex_ao`
        morph deltas via `emit_decode_vertex_ao_spv`, and reading per-instance `instance_param` from
        `BIND_AAA_INSTANCES`, #077)."""
        var wpo_ir = self.compile_ir(optimize=True).slice_wpo()
        var vrep = validate_ir(wpo_ir)
        if not vrep.valid:
            return List[UInt32]()

        var m = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
        var b_verts = m.buffer(BIND_AAA_VERTICES)
        var b_indices = m.buffer(BIND_AAA_INDICES)
        var b_meshlets = m.buffer(BIND_AAA_MESHLETS)
        var b_instances = m.buffer(BIND_AAA_INSTANCES)
        var b_globals = m.buffer(BIND_AAA_GLOBALS)
        var b_draw_pairs = m.buffer(BIND_AAA_DRAW_PAIRS)
        _ = b_indices
        var out_vis = m.add_stage_io(STORAGE_OUTPUT, m.type_uvec2, location=0, flat=True)

        var real_vtx = m.vertex_index()
        var draw_slot = m.instance_index()
        var inst_var = m.uvar(draw_slot)
        var ml_var = m.uvar(m.uint(0))
        var direct_meshlet = m.push_word(3)
        m.begin_if(m.ine(direct_meshlet, m.uint(0)))
        m.store(ml_var, m.isub(direct_meshlet, m.uint(1)))
        m.begin_else()
        var dp_off = m.imul(draw_slot, m.uint(2))
        m.store(inst_var, m.load_word(b_draw_pairs, dp_off))
        m.store(ml_var, m.load_word(b_draw_pairs, m.iadd(dp_off, m.uint(1))))
        m.end_if()
        var inst_id = m.load_u(inst_var)
        var ml_id = m.load_u(ml_var)

        var ml_base = m.imul(ml_id, m.uint(12))
        var ml_mat = m.load_word(b_meshlets, m.iadd(ml_base, m.uint(11)))
        var inst_base = m.imul(inst_id, m.uint(UInt32(AAA_INSTANCE_WORDS)))
        var mat_override = m.load_word(b_instances, m.iadd(inst_base, m.uint(34)))
        var mat_ov16 = m.bit_and(mat_override, m.uint(0xFFFF))
        var final_mat = m.select_u(m.ieq(mat_ov16, m.uint(0xFFFF)), ml_mat, mat_ov16)

        var v_base = m.imul(real_vtx, m.uint(12))
        var lpx = m.load_float(b_verts, v_base)
        var lpy = m.load_float(b_verts, m.iadd(v_base, m.uint(1)))
        var lpz = m.load_float(b_verts, m.iadd(v_base, m.uint(2)))
        var lnx = m.load_float(b_verts, m.iadd(v_base, m.uint(3)))
        var lny = m.load_float(b_verts, m.iadd(v_base, m.uint(4)))
        var lnz = m.load_float(b_verts, m.iadd(v_base, m.uint(5)))
        var uv_u = m.load_float(b_verts, m.iadd(v_base, m.uint(9)))
        var uv_v = m.load_float(b_verts, m.iadd(v_base, m.uint(10)))
        var vtx_meta = m.load_word(b_verts, m.iadd(v_base, m.uint(11)))
        var vtx_ao = emit_decode_vertex_ao_spv(m, vtx_meta)

        var wp0 = emit_mat4_mul_point(m, b_instances, inst_base, lpx, lpy, lpz)
        var wn0 = emit_mat4_mul_dir(m, b_instances, inst_base, lnx, lny, lnz)
        var time_f = m.load_float(b_globals, m.uint(123))
        var shader_slot_id = m.push_word(9)
        var cam_x = m.load_float(b_globals, m.uint(32))
        var cam_y = m.load_float(b_globals, m.uint(33))
        var cam_z = m.load_float(b_globals, m.uint(34))

        var input_map = Dict[String, UInt32]()
        input_map["world_pos.x"] = wp0[0]
        input_map["world_pos.y"] = wp0[1]
        input_map["world_pos.z"] = wp0[2]
        input_map["local_pos.x"] = lpx
        input_map["local_pos.y"] = lpy
        input_map["local_pos.z"] = lpz
        input_map["normal.x"] = wn0[0]
        input_map["normal.y"] = wn0[1]
        input_map["normal.z"] = wn0[2]
        input_map["uv.x"] = uv_u
        input_map["uv.y"] = uv_v
        input_map["vertex_ao"] = vtx_ao
        input_map["camera_pos.x"] = cam_x
        input_map["camera_pos.y"] = cam_y
        input_map["camera_pos.z"] = cam_z
        input_map["time"] = time_f
        input_map["instance_id"] = inst_id
        input_map["material_id"] = final_mat
        var ip_off_v = m.iadd(inst_base, m.uint(UInt32(AAA_INSTANCE_PARAM_WORD)))
        input_map["instance_param"] = m.load_float(b_instances, ip_off_v)
        for ai in range(16):
            input_map["u_audio_" + String(ai)] = m.load_float(
                b_globals, m.uint(UInt32(AAA_GLOBALS_AUDIO_TELEMETRY_WORD + ai))
            )

        var param_map = _bind_live_surface_params_spirv(
            m, b_globals, shader_slot_id, self.params, wpo_ir
        )

        var buf_map = Dict[Int, UInt32]()
        buf_map[BIND_AAA_GLOBALS] = b_globals
        var empty_lds_p = Dict[Int, UInt32]()
        var empty_lds_v = Dict[Int, UInt32]()
        var out_map = lower_ir_body_into_spirv(
            wpo_ir, m, input_map, param_map, buf_map, empty_lds_p, empty_lds_v
        )
        var dx = out_map.get("world_pos_offset.x").or_else(m.float(0.0))
        var dy = out_map.get("world_pos_offset.y").or_else(m.float(0.0))
        var dz = out_map.get("world_pos_offset.z").or_else(m.float(0.0))
        var wx = m.fadd(wp0[0], dx)
        var wy = m.fadd(wp0[1], dy)
        var wz = m.fadd(wp0[2], dz)

        var vp_off = m.push_word(0)
        var clip = emit_mat4_mul_point(m, b_globals, vp_off, wx, wy, wz)
        var jx = m.push_float(1)
        var jy = m.push_float(2)
        m.write_clip_position(m.fma(jx, clip[3], clip[0]), m.fma(jy, clip[3], clip[1]), clip[2], clip[3])

        var pay0 = m.bit_or(
            m.shl(m.bit_and(inst_id, m.uint(0x3FF)), m.uint(22)),
            m.umin(m.iadd(ml_id, m.uint(1)), m.uint(0x3FFFFF)),
        )
        var pay1_base = m.bit_or(
            m.shl(final_mat, m.uint(16)),
            m.shl(m.bit_and(m.shr(inst_id, m.uint(10)), m.uint(0xFF)), m.uint(8)),
        )
        emit(m.code, OP_STORE, out_vis[1], m.uvec2(pay0, pay1_base))
        return _gate_validated_spirv(m.finish())

    def compile_spirv_wpo_forward_vertex(self) -> List[UInt32]:
        """Lowers the dead-output-sliced `slice_wpo()` graph into a Forward-Alpha `MODEL_VERTEX`
        SPIR-V 1.5 shader matching `compile_spirv_forward_alpha`'s exact ABI (`loc 0 = vec3 world_pos`,
        `loc 1 = vec3 world_normal`, `loc 2 = vec2 uv`), pulling 48 B vertices + `vertex_ao` from
        `BIND_AAA_VERTICES` and `instance_param` from `BIND_AAA_INSTANCES` (#077)."""
        var wpo_ir = self.compile_ir(optimize=True).slice_wpo()
        var vrep = validate_ir(wpo_ir)
        if not vrep.valid:
            return List[UInt32]()

        var m = AaaSpirvModule(MODEL_VERTEX, push_words=AAA_PUSH_WORDS)
        var b_verts = m.buffer(BIND_AAA_VERTICES)
        var b_instances = m.buffer(BIND_AAA_INSTANCES)
        var b_globals = m.buffer(BIND_AAA_GLOBALS)
        var out_world_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec3, 0)
        var out_nrm_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec3, 1)
        var out_uv_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec2, 2)

        var real_vtx = m.vertex_index()
        var inst_idx = m.instance_index()
        var v_base = m.imul(real_vtx, m.uint(12))
        var inst_base = m.imul(inst_idx, m.uint(UInt32(AAA_INSTANCE_WORDS)))

        var lpx = m.load_float(b_verts, v_base)
        var lpy = m.load_float(b_verts, m.iadd(v_base, m.uint(1)))
        var lpz = m.load_float(b_verts, m.iadd(v_base, m.uint(2)))
        var lnx = m.load_float(b_verts, m.iadd(v_base, m.uint(3)))
        var lny = m.load_float(b_verts, m.iadd(v_base, m.uint(4)))
        var lnz = m.load_float(b_verts, m.iadd(v_base, m.uint(5)))
        var uv_u = m.load_float(b_verts, m.iadd(v_base, m.uint(9)))
        var uv_v = m.load_float(b_verts, m.iadd(v_base, m.uint(10)))
        var vtx_meta = m.load_word(b_verts, m.iadd(v_base, m.uint(11)))
        var vtx_ao = emit_decode_vertex_ao_spv(m, vtx_meta)

        var wp0 = emit_mat4_mul_point(m, b_instances, inst_base, lpx, lpy, lpz)
        var wn0 = emit_mat4_mul_dir(m, b_instances, inst_base, lnx, lny, lnz)
        var time_f = m.push_float(0)
        var shader_slot_id = m.push_word(9)
        var cam_x = m.load_float(b_globals, m.uint(32))
        var cam_y = m.load_float(b_globals, m.uint(33))
        var cam_z = m.load_float(b_globals, m.uint(34))

        var input_map = Dict[String, UInt32]()
        input_map["world_pos.x"] = wp0[0]
        input_map["world_pos.y"] = wp0[1]
        input_map["world_pos.z"] = wp0[2]
        input_map["local_pos.x"] = lpx
        input_map["local_pos.y"] = lpy
        input_map["local_pos.z"] = lpz
        input_map["normal.x"] = wn0[0]
        input_map["normal.y"] = wn0[1]
        input_map["normal.z"] = wn0[2]
        input_map["uv.x"] = uv_u
        input_map["uv.y"] = uv_v
        input_map["vertex_ao"] = vtx_ao
        input_map["camera_pos.x"] = cam_x
        input_map["camera_pos.y"] = cam_y
        input_map["camera_pos.z"] = cam_z
        input_map["time"] = time_f
        input_map["instance_id"] = inst_idx
        var ip_off_v = m.iadd(inst_base, m.uint(UInt32(AAA_INSTANCE_PARAM_WORD)))
        input_map["instance_param"] = m.load_float(b_instances, ip_off_v)
        for ai in range(16):
            input_map["u_audio_" + String(ai)] = m.load_float(
                b_globals, m.uint(UInt32(AAA_GLOBALS_AUDIO_TELEMETRY_WORD + ai))
            )

        var param_map = _bind_live_surface_params_spirv(
            m, b_globals, shader_slot_id, self.params, wpo_ir
        )

        var buf_map = Dict[Int, UInt32]()
        buf_map[BIND_AAA_GLOBALS] = b_globals
        var empty_lds_p = Dict[Int, UInt32]()
        var empty_lds_v = Dict[Int, UInt32]()
        var out_map = lower_ir_body_into_spirv(
            wpo_ir, m, input_map, param_map, buf_map, empty_lds_p, empty_lds_v
        )
        var dx = out_map.get("world_pos_offset.x").or_else(m.float(0.0))
        var dy = out_map.get("world_pos_offset.y").or_else(m.float(0.0))
        var dz = out_map.get("world_pos_offset.z").or_else(m.float(0.0))
        var wx = m.fadd(wp0[0], dx)
        var wy = m.fadd(wp0[1], dy)
        var wz = m.fadd(wp0[2], dz)
        emit(m.code, OP_STORE, out_world_io[1], m.vec3(wx, wy, wz))
        emit(m.code, OP_STORE, out_nrm_io[1], m.vec3(wn0[0], wn0[1], wn0[2]))
        emit(m.code, OP_STORE, out_uv_io[1], m.vec2(uv_u, uv_v))

        var clip = emit_mat4_mul_point(m, b_globals, m.uint(0), wx, wy, wz)
        var jx = m.load_float(b_globals, m.uint(101))
        var jy = m.load_float(b_globals, m.uint(102))
        m.write_clip_position(m.fma(jx, clip[3], clip[0]), m.fma(jy, clip[3], clip[1]), clip[2], clip[3])
        return _gate_validated_spirv(m.finish())

    def compile_spirv_wpo_vertex(self) -> List[UInt32]:
        """Default WPO vertex SPIR-V emitter targeting the `R32G32_UINT` VisBuffer64 pipeline
        (`compile_spirv_wpo_vis_vertex`). Use `compile_spirv_wpo_forward_vertex` for forward-alpha passes."""
        return self.compile_spirv_wpo_vis_vertex()

    def compile_spirv_forward_alpha(self) -> List[UInt32]:
        """Lowers this `SurfaceShader`'s optimized `ShaderIrGraph` directly into a valid
        `MODEL_FRAGMENT` forward-alpha SPIR-V 1.5 shader binding camera (`BIND_AAA_GLOBALS`),
        material (`BIND_AAA_MATERIALS`), and clustered-light (`BIND_AAA_CLUSTERS`) SSBOs."""
        var ir = self.compile_ir(optimize=True)
        var vrep = validate_ir(ir)
        if not vrep.valid:
            return List[UInt32]()

        var m = AaaSpirvModule(MODEL_FRAGMENT, push_words=AAA_PUSH_WORDS, enable_bindless=ir.uses_texture)
        var b_materials = m.buffer(BIND_AAA_MATERIALS)
        var b_globals = m.buffer(BIND_AAA_GLOBALS)
        var b_clusters = m.buffer(BIND_AAA_CLUSTERS)

        var in_world_io = m.add_stage_io(STORAGE_INPUT, m.type_vec3, 0)
        var in_nrm_io = m.add_stage_io(STORAGE_INPUT, m.type_vec3, 1)
        var in_uv_io = m.add_stage_io(STORAGE_INPUT, m.type_vec2, 2)
        var out_rgba_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec4, 0)

        var wpos_v = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec3, wpos_v, in_world_io[1])
        var nrm_v = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec3, nrm_v, in_nrm_io[1])
        var uv_v = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec2, uv_v, in_uv_io[1])
        var time_f = m.push_float(0)
        var mat_id_u = m.push_word(2)
        var shader_slot_id = m.push_word(9)

        var wx = m.extract_f(wpos_v, 0)
        var wy = m.extract_f(wpos_v, 1)
        var wz = m.extract_f(wpos_v, 2)
        var nx_r = m.extract_f(nrm_v, 0)
        var ny_r = m.extract_f(nrm_v, 1)
        var nz_r = m.extract_f(nrm_v, 2)
        var n_inv = m.inverse_sqrt(m.nmax(m.fma(nx_r, nx_r, m.fma(ny_r, ny_r, m.fmul(nz_r, nz_r))), m.float(1e-12)))
        var nx = m.fmul(nx_r, n_inv)
        var ny = m.fmul(ny_r, n_inv)
        var nz = m.fmul(nz_r, n_inv)

        # Camera position & view direction from `BIND_AAA_GLOBALS[32..34]`
        var cam_x = m.load_float(b_globals, m.uint(32))
        var cam_y = m.load_float(b_globals, m.uint(33))
        var cam_z = m.load_float(b_globals, m.uint(34))
        var vdx = m.fsub(cam_x, wx)
        var vdy = m.fsub(cam_y, wy)
        var vdz = m.fsub(cam_z, wz)
        var v_inv = m.inverse_sqrt(m.nmax(m.fma(vdx, vdx, m.fma(vdy, vdy, m.fmul(vdz, vdz))), m.float(1e-12)))
        var vx = m.fmul(vdx, v_inv)
        var vy = m.fmul(vdy, v_inv)
        var vz = m.fmul(vdz, v_inv)

        # Material SSBO base albedo/roughness/metallic/AO from `BIND_AAA_MATERIALS`
        var mat_base = m.imul(mat_id_u, m.uint(UInt32(AAA_MATERIAL_WORDS)))
        var mat_r = m.load_float(b_materials, mat_base)
        var mat_g = m.load_float(b_materials, m.iadd(mat_base, m.uint(1)))
        var mat_b = m.load_float(b_materials, m.iadd(mat_base, m.uint(2)))
        var mat_rgh = m.load_float(b_materials, m.iadd(mat_base, m.uint(4)))
        var mat_met = m.load_float(b_materials, m.iadd(mat_base, m.uint(5)))

        var input_map = Dict[String, UInt32]()
        input_map["world_pos.x"] = wx
        input_map["world_pos.y"] = wy
        input_map["world_pos.z"] = wz
        input_map["local_pos.x"] = wx
        input_map["local_pos.y"] = wy
        input_map["local_pos.z"] = wz
        input_map["normal.x"] = nx
        input_map["normal.y"] = ny
        input_map["normal.z"] = nz
        input_map["uv.x"] = m.extract_f(uv_v, 0)
        input_map["uv.y"] = m.extract_f(uv_v, 1)
        input_map["view_dir.x"] = vx
        input_map["view_dir.y"] = vy
        input_map["view_dir.z"] = vz
        input_map["camera_pos.x"] = cam_x
        input_map["camera_pos.y"] = cam_y
        input_map["camera_pos.z"] = cam_z
        input_map["time"] = time_f
        input_map["color.x"] = mat_r
        input_map["color.y"] = mat_g
        input_map["color.z"] = mat_b
        input_map["values.x"] = mat_rgh
        input_map["values.y"] = mat_met
        input_map["values.z"] = m.float(1.0)
        input_map["vertex_ao"] = m.float(1.0)
        input_map["material_id"] = mat_id_u
        for ai in range(16):
            input_map["u_audio_" + String(ai)] = m.load_float(
                b_globals, m.uint(UInt32(AAA_GLOBALS_AUDIO_TELEMETRY_WORD + ai))
            )

        # Live `ShaderParamBlock` reads from `b_globals` with static default fallback
        var param_map = _bind_live_surface_params_spirv(
            m, b_globals, shader_slot_id, self.params, ir
        )

        var bindless_var = UInt32(0)
        var bindless_ptr_type = UInt32(0)
        if ir.uses_texture:
            var bp = m.bindless_sampled_array_2d(0, Int(BINDLESS_MAX_SLOTS))
            bindless_var = bp[0]
            bindless_ptr_type = bp[1]

        var buf_map = Dict[Int, UInt32]()
        buf_map[BIND_AAA_MATERIALS] = b_materials
        buf_map[BIND_AAA_GLOBALS] = b_globals
        buf_map[BIND_AAA_CLUSTERS] = b_clusters
        var empty_lds_p = Dict[Int, UInt32]()
        var empty_lds_v = Dict[Int, UInt32]()
        var out_map = lower_ir_body_into_spirv(
            ir, m, input_map, param_map, buf_map, empty_lds_p, empty_lds_v, bindless_var, bindless_ptr_type
        )

        var bc_r = out_map.get("base_color.x").or_else(mat_r)
        var bc_g = out_map.get("base_color.y").or_else(mat_g)
        var bc_b = out_map.get("base_color.z").or_else(mat_b)
        var rgh = m.nclamp(out_map.get("roughness").or_else(mat_rgh), m.float(0.045), m.float(1.0))
        var met = m.nclamp(out_map.get("metallic").or_else(mat_met), m.float(0.0), m.float(1.0))
        var em_r = out_map.get("emissive.x").or_else(m.float(0.0))
        var em_g = out_map.get("emissive.y").or_else(m.float(0.0))
        var em_b = out_map.get("emissive.z").or_else(m.float(0.0))
        var op_a = m.nclamp(out_map.get("opacity").or_else(m.float(1.0)), m.float(0.0), m.float(1.0))

        # Sun directional + SH0 ambient from `BIND_AAA_GLOBALS`
        var sun_x = m.load_float(b_globals, m.uint(48))
        var sun_y = m.load_float(b_globals, m.uint(49))
        var sun_z = m.load_float(b_globals, m.uint(50))
        var sun_r = m.load_float(b_globals, m.uint(52))
        var sun_g = m.load_float(b_globals, m.uint(53))
        var sun_b = m.load_float(b_globals, m.uint(54))
        var ibl_i = m.nmax(m.load_float(b_globals, m.uint(55)), m.float(0.15))
        var sh0_r = m.nmax(m.load_float(b_globals, m.uint(72)), m.float(0.18))
        var sh0_g = m.nmax(m.load_float(b_globals, m.uint(73)), m.float(0.20))
        var sh0_b = m.nmax(m.load_float(b_globals, m.uint(74)), m.float(0.24))

        var one_f = m.float(1.0)
        var zero_f = m.float(0.0)
        var inv_pi = m.float(0.318309886)
        var diff_k = m.fmul(m.fsub(one_f, met), inv_pi)
        var spec_f0_r = m.fma(m.fsub(bc_r, m.float(0.04)), met, m.float(0.04))
        var spec_f0_g = m.fma(m.fsub(bc_g, m.float(0.04)), met, m.float(0.04))
        var spec_f0_b = m.fma(m.fsub(bc_b, m.float(0.04)), met, m.float(0.04))
        var alpha_r = m.fmul(rgh, rgh)
        var a2 = m.fmul(alpha_r, alpha_r)

        var ndl_sun = m.nmax(m.fma(nx, sun_x, m.fma(ny, sun_y, m.fmul(nz, sun_z))), zero_f)
        var hx_s = m.fadd(sun_x, vx)
        var hy_s = m.fadd(sun_y, vy)
        var hz_s = m.fadd(sun_z, vz)
        var h_inv_s = m.inverse_sqrt(m.nmax(m.fma(hx_s, hx_s, m.fma(hy_s, hy_s, m.fmul(hz_s, hz_s))), m.float(1e-8)))
        var ndh_s = m.nmax(m.fmul(m.fma(nx, hx_s, m.fma(ny, hy_s, m.fmul(nz, hz_s))), h_inv_s), zero_f)
        var d_den_s = m.fma(m.fmul(ndh_s, ndh_s), m.fsub(a2, one_f), one_f)
        var ggx_s = m.fdiv(a2, m.nmax(m.fmul(m.float(3.14159265), m.fmul(d_den_s, d_den_s)), m.float(1e-5)))
        var spec_s = m.fmul(ggx_s, m.float(0.25))

        var acc_r = m.fvar(m.fma(m.fmul(bc_r, sh0_r), ibl_i, m.fma(m.fma(m.fmul(bc_r, diff_k), one_f, m.fmul(spec_f0_r, spec_s)), m.fmul(sun_r, ndl_sun), em_r)))
        var acc_g = m.fvar(m.fma(m.fmul(bc_g, sh0_g), ibl_i, m.fma(m.fma(m.fmul(bc_g, diff_k), one_f, m.fmul(spec_f0_g, spec_s)), m.fmul(sun_g, ndl_sun), em_g)))
        var acc_b = m.fvar(m.fma(m.fmul(bc_b, sh0_b), ibl_i, m.fma(m.fma(m.fmul(bc_b, diff_k), one_f, m.fmul(spec_f0_b, spec_s)), m.fmul(sun_b, ndl_sun), em_b)))

        # Clustered punctual light accumulation from `BIND_AAA_CLUSTERS`
        var l_count = m.umin(m.load_word(b_clusters, m.uint(0)), m.uint(64))
        var li_var = m.uvar(m.uint(0))
        m.begin_loop()
        var li = m.load_u(li_var)
        m.break_if(m.uge(li, l_count))
        var lb = m.iadd(m.uint(16), m.imul(li, m.uint(16)))
        var lpx = m.fsub(m.load_float(b_clusters, lb), wx)
        var lpy = m.fsub(m.load_float(b_clusters, m.iadd(lb, m.uint(1))), wy)
        var lpz = m.fsub(m.load_float(b_clusters, m.iadd(lb, m.uint(2))), wz)
        var lrad = m.nmax(m.load_float(b_clusters, m.iadd(lb, m.uint(3))), m.float(0.01))
        var lcr = m.load_float(b_clusters, m.iadd(lb, m.uint(4)))
        var lcg = m.load_float(b_clusters, m.iadd(lb, m.uint(5)))
        var lcb = m.load_float(b_clusters, m.iadd(lb, m.uint(6)))
        var d2 = m.fma(lpx, lpx, m.fma(lpy, lpy, m.fmul(lpz, lpz)))
        var inv_d = m.inverse_sqrt(m.nmax(d2, m.float(1e-4)))
        var ldx = m.fmul(lpx, inv_d)
        var ldy = m.fmul(lpy, inv_d)
        var ldz = m.fmul(lpz, inv_d)
        var ndl_l = m.nmax(m.fma(nx, ldx, m.fma(ny, ldy, m.fmul(nz, ldz))), zero_f)
        var r2 = m.fmul(lrad, lrad)
        var w_att = m.nmax(m.fsub(one_f, m.fdiv(d2, r2)), zero_f)
        var att = m.fmul(m.fmul(w_att, w_att), m.fdiv(one_f, m.fadd(d2, m.float(0.25))))
        var l_fac = m.fmul(ndl_l, att)
        m.store(acc_r, m.fma(m.fmul(bc_r, diff_k), m.fmul(lcr, l_fac), m.load_f(acc_r)))
        m.store(acc_g, m.fma(m.fmul(bc_g, diff_k), m.fmul(lcg, l_fac), m.load_f(acc_g)))
        m.store(acc_b, m.fma(m.fmul(bc_b, diff_k), m.fmul(lcb, l_fac), m.load_f(acc_b)))
        m.store(li_var, m.iadd(li, m.uint(1)))
        m.end_loop()

        var frag_rgba = m.vec4(m.load_f(acc_r), m.load_f(acc_g), m.load_f(acc_b), op_a)
        emit(m.code, OP_STORE, out_rgba_io[1], frag_rgba)
        return _gate_validated_spirv(m.finish())
