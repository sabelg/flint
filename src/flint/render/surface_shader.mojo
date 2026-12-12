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
from flint.render.aaa_bsdf import (
    AAA_MATERIAL_WORDS,
    AAA_MAT_MAX_TEX_ID,
    emit_decode_material_tex_ids,
)
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS, AAA_PUSH_WORDS
from flint.render.aaa_visbuffer_shade import (
    AAA_SHADE_CLASS_CUSTOM,
    emit_visbuffer_shade_lighting_and_output,
    emit_visbuffer_shade_preamble,
)
from flint.render.material_graph import SurfaceMaterialOutputs
from flint.render.shader_dsl import (
    AAA_GLOBALS_AUDIO_TELEMETRY_WORD,
    BINDLESS_MAX_SLOTS,
    BINDLESS_TEX_NONE_U16,
    IR_OP_PARAM_F32,
    IR_STAGE_SURFACE,
    IR_TYPE_F32,
    SHADER_PARAM_MAX_FLOATS,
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
        """Compiles this `SurfaceShader` through the unified `ShaderIrGraph` v2 optimizer & validator
        (const-fold, CSE, DCE, SSA/binding validation) into a VisBuffer SPIR-V 1.5 compute module."""
        var ir = self.compile_ir(optimize=True)
        var vrep = validate_ir(ir)

        var dsl = ShaderDsl(
            MODEL_GL_COMPUTE,
            group_width=8,
            group_height=8,
            push_words=AAA_PUSH_WORDS,
            enable_bindless=True,
            enable_ray_query=enable_ray_query,
        )
        var pre = emit_visbuffer_shade_preamble(
            dsl.raw_module()[],
            enable_ray_query,
            AAA_SHADE_CLASS_CUSTOM,
            use_tile_list=use_tile_list,
            custom_shader_push_check=True,
        )
        var shader_slot_id = dsl.raw_module()[].push_word(9)
        dsl.configure_spirv_param_source(pre.b_globals, shader_slot_id, self.params)

        var mat_out: SurfaceMaterialOutputs
        if ir.is_portable and vrep.valid:
            # Unified IR-first path: bind only live inputs & live params from the optimized IR!
            var live_in = Dict[String, Bool]()
            for i in range(len(ir.inputs)):
                live_in[ir.inputs[i].name] = True

            var param_map = Dict[Int, UInt32]()
            for i in range(len(ir.insts)):
                if ir.insts[i].op == IR_OP_PARAM_F32:
                    var slot = Int(ir.insts[i].const_u32)
                    if not param_map.get(slot):
                        var pv = dsl._emit_param_slot_f32(slot, self.params.values[slot], "param_" + String(slot))
                        param_map[slot] = pv.id

            ref mod = dsl.raw_module()[]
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
            )
            var bc_x = out_map.get("base_color.x").or_else(mod.float(0.8))
            var bc_y = out_map.get("base_color.y").or_else(mod.float(0.8))
            var bc_z = out_map.get("base_color.z").or_else(mod.float(0.8))
            var nt_x = out_map.get("normal_ts.x").or_else(mod.float(0.0))
            var nt_y = out_map.get("normal_ts.y").or_else(mod.float(0.0))
            var nt_z = out_map.get("normal_ts.z").or_else(mod.float(1.0))
            var rgh_id = out_map.get("roughness").or_else(mod.float(0.5))
            var met_id = out_map.get("metallic").or_else(mod.float(0.0))
            var em_x = out_map.get("emissive.x").or_else(mod.float(0.0))
            var em_y = out_map.get("emissive.y").or_else(mod.float(0.0))
            var em_z = out_map.get("emissive.z").or_else(mod.float(0.0))
            var op_id = out_map.get("opacity").or_else(mod.float(1.0))
            var cc_id = out_map.get("clearcoat").or_else(mod.float(0.0))
            var ccr_id = out_map.get("clearcoat_roughness").or_else(mod.float(0.1))
            var wpo_x_id = out_map.get("world_pos_offset.x").or_else(mod.float(0.0))
            var wpo_y_id = out_map.get("world_pos_offset.y").or_else(mod.float(0.0))
            var wpo_z_id = out_map.get("world_pos_offset.z").or_else(mod.float(0.0))
            mat_out = SurfaceMaterialOutputs(
                GpuVec3(dsl.mod_addr, bc_x, bc_y, bc_z),
                GpuVec3(dsl.mod_addr, nt_x, nt_y, nt_z),
                GpuF32(dsl.mod_addr, rgh_id),
                GpuF32(dsl.mod_addr, met_id),
                GpuVec3(dsl.mod_addr, em_x, em_y, em_z),
                GpuF32(dsl.mod_addr, op_id),
                GpuF32(dsl.mod_addr, cc_id),
                GpuF32(dsl.mod_addr, ccr_id),
                GpuVec3(dsl.mod_addr, wpo_x_id, wpo_y_id, wpo_z_id),
            )
        else:
            # Non-portable fallback (e.g., direct hardware ray-query inside custom SurfaceShader)
            var param_ids = StaticTuple[UInt32, SHADER_PARAM_MAX_FLOATS](0)
            for p_i in range(SHADER_PARAM_MAX_FLOATS):
                var p_val = dsl._emit_param_slot_f32(p_i, self.params.values[p_i], "param_" + String(p_i))
                param_ids[p_i] = p_val.id

            ref mod = dsl.raw_module()[]
            var mb = mod.imul(pre.mat_id, mod.uint(UInt32(AAA_MATERIAL_WORDS)))
            var color = GpuVec3(
                dsl.mod_addr,
                mod.load_float(pre.b_materials, mb),
                mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(1))),
                mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(2))),
            )
            var values = GpuVec3(
                dsl.mod_addr,
                mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(16))),
                mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(17))),
                mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(18))),
            )
            var tex_ids = emit_decode_material_tex_ids(mod, pre.b_materials, mb)
            var max_tex_u = mod.uint(UInt32(AAA_MAT_MAX_TEX_ID))
            var has_alb = mod.ult(tex_ids[0], max_tex_u)
            var has_nrm = mod.ult(tex_ids[1], max_tex_u)
            var has_orm = mod.ult(tex_ids[2], max_tex_u)
            var has_det = mod.ult(tex_ids[3], max_tex_u)
            var safe_alb = mod.select_u(has_alb, tex_ids[0], mod.uint(0))
            var cam_pos = GpuVec3(
                dsl.mod_addr,
                mod.load_float(pre.b_globals, mod.uint(32)),
                mod.load_float(pre.b_globals, mod.uint(33)),
                mod.load_float(pre.b_globals, mod.uint(34)),
            )
            var inp = SurfaceShaderInputs(
                world_pos=GpuVec3(dsl.mod_addr, pre.wx, pre.wy, pre.wz),
                local_pos=GpuVec3(dsl.mod_addr, pre.cur_loc_x, pre.cur_loc_y, pre.cur_loc_z),
                normal=GpuVec3(dsl.mod_addr, pre.wn_geom[0], pre.wn_geom[1], pre.wn_geom[2]),
                uv=GpuVec2(dsl.mod_addr, pre.uv_u, pre.uv_v),
                view_dir=GpuVec3(dsl.mod_addr, pre.vx, pre.vy, pre.vz),
                time=GpuF32(dsl.mod_addr, pre.time_sec),
                color=color,
                values=values,
                has_texture=GpuBool(dsl.mod_addr, has_alb),
                _texture=BindlessTex2D(dsl.mod_addr, pre.bindless_arr[0], pre.bindless_arr[1]),
                _slot=GpuU32(dsl.mod_addr, safe_alb),
                ddx_uv=GpuVec2(dsl.mod_addr, pre.ddx_u, pre.ddx_v),
                ddy_uv=GpuVec2(dsl.mod_addr, pre.ddy_u, pre.ddy_v),
                albedo_tex=GpuU32(dsl.mod_addr, tex_ids[0]),
                normal_tex=GpuU32(dsl.mod_addr, tex_ids[1]),
                orm_tex=GpuU32(dsl.mod_addr, tex_ids[2]),
                detail_tex=GpuU32(dsl.mod_addr, tex_ids[3]),
                has_normal_tex=GpuBool(dsl.mod_addr, has_nrm),
                has_orm_tex=GpuBool(dsl.mod_addr, has_orm),
                has_detail_tex=GpuBool(dsl.mod_addr, has_det),
                vertex_ao=GpuF32(dsl.mod_addr, pre.vtx_ao),
                instance_id=GpuU32(dsl.mod_addr, pre.inst_id),
                material_id=GpuU32(dsl.mod_addr, pre.mat_id),
                camera_pos=cam_pos,
                _param_ids=param_ids,
            )
            mat_out = (
                self._mat_eval_fn(dsl, inp)
                if self._uses_mat_outputs
                else self._eval_fn(dsl, inp).to_material_outputs(dsl)
            )

        var bc_r = clamp_f(mat_out.base_color.x(), Float32(0.0), Float32(1.0))
        var bc_g = clamp_f(mat_out.base_color.y(), Float32(0.0), Float32(1.0))
        var bc_b = clamp_f(mat_out.base_color.z(), Float32(0.0), Float32(1.0))
        var rgh_c = clamp_f(mat_out.roughness, Float32(0.04), Float32(1.0))
        var met_c = clamp_f(mat_out.metallic, Float32(0.0), Float32(1.0))
        var cc_c = clamp_f(mat_out.clearcoat, Float32(0.0), Float32(1.0))
        var cc_r_c = clamp_f(mat_out.clearcoat_roughness, Float32(0.04), Float32(1.0))
        var em_r = max_f(mat_out.emissive.x(), Float32(0.0))
        var em_g = max_f(mat_out.emissive.y(), Float32(0.0))
        var em_b = max_f(mat_out.emissive.z(), Float32(0.0))

        var n_len2 = dot(mat_out.normal_ts, mat_out.normal_ts)
        var n_is_zero = n_len2.lt(Float32(1e-6))
        var inv_n = Float32(1.0) / sqrt_f(max_f(n_len2, Float32(1e-6)))
        var safe_nts = select_vec3(
            n_is_zero,
            dsl.vec3_const(0.0, 0.0, 1.0),
            mat_out.normal_ts * inv_n,
        )

        var wpo_x = clamp_f(mat_out.world_pos_offset.x(), Float32(-1000.0), Float32(1000.0))
        var wpo_y = clamp_f(mat_out.world_pos_offset.y(), Float32(-1000.0), Float32(1000.0))
        var wpo_z = clamp_f(mat_out.world_pos_offset.z(), Float32(-1000.0), Float32(1000.0))

        var m = dsl.raw_module()
        var eff_wx = m[].fadd(pre.wx, wpo_x.id)
        var eff_wy = m[].fadd(pre.wy, wpo_y.id)
        var eff_wz = m[].fadd(pre.wz, wpo_z.id)

        if self.shading_model == SURFACE_SHADING_UNLIT:
            var out_r = m[].fadd(bc_r.id, em_r.id)
            var out_g = m[].fadd(bc_g.id, em_g.id)
            var out_b = m[].fadd(bc_b.id, em_b.id)
            m[].store_float(pre.b_hdr, pre.out_pix_base, out_r)
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(1)), out_g)
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(2)), out_b)
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(3)), pre.z_lin)
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(4)), pre.vel_u)
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(5)), pre.vel_v)
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(6)), pre.wn_geom[0])
            m[].store_float(pre.b_hdr, m[].iadd(pre.out_pix_base, m[].uint(7)), pre.wn_geom[1])
            return dsl.finish()

        var alb_r_v = m[].fvar(bc_r.id)
        var alb_g_v = m[].fvar(bc_g.id)
        var alb_b_v = m[].fvar(bc_b.id)
        var spec_fac_v = m[].fvar(m[].float(1.0))
        var rough_v = m[].fvar(rgh_c.id)
        var metal_v = m[].fvar(met_c.id)
        var ccoat_r_v = m[].fvar(cc_r_c.id)
        var em_r_v = m[].fvar(em_r.id)
        var em_g_v = m[].fvar(em_g.id)
        var em_b_v = m[].fvar(em_b.id)
        var tn_x_v = m[].fvar(safe_nts.x().id)
        var tn_y_v = m[].fvar(safe_nts.y().id)
        var tn_z_v = m[].fvar(safe_nts.z().id)
        var mat_ao_v = m[].fvar(pre.vtx_ao)
        var road_paint_orm_v = m[].fvar(m[].float(-1.0))

        var zero_f = m[].float(0.0)
        var one_f = m[].float(1.0)
        var false_b = m[].ieq(m[].uint(1), m[].uint(0))
        var multilobe = self.shading_model == SURFACE_SHADING_PBR_MULTILOBE

        emit_visbuffer_shade_lighting_and_output(
            m[],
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
            cc_c.id,
            ccoat_r_v,
            em_r_v,
            em_g_v,
            em_b_v,
            one_f,
            zero_f,
            zero_f,
            m[].float(380.0),
            m[].float(1.65),
            zero_f,
            zero_f,
            zero_f,
            m[].float(0.5),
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
            m[].uint(0x3F),
            enable_ray_query=enable_ray_query,
            is_all=False,
            emit_clearcoat=True,
            emit_iridescence=multilobe,
            emit_sheen=multilobe,
            emit_sss=multilobe,
            emit_wetness=False,
            emit_parallax=False,
        )
        return dsl.finish()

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

    def compile_spirv_wpo_vertex(self) -> List[UInt32]:
        """Lowers the dead-output-sliced `slice_wpo()` graph directly into a valid `MODEL_VERTEX`
        SPIR-V 1.5 shader that displaces vertex world positions by `world_pos_offset`."""
        var wpo_ir = self.compile_ir(optimize=True).slice_wpo()
        var vrep = validate_ir(wpo_ir)
        if not vrep.valid:
            return List[UInt32]()

        var m = AaaSpirvModule(MODEL_VERTEX, push_words=4)
        var in_pos_io = m.add_stage_io(STORAGE_INPUT, m.type_vec3, 0)
        var in_nrm_io = m.add_stage_io(STORAGE_INPUT, m.type_vec3, 1)
        var in_uv_io = m.add_stage_io(STORAGE_INPUT, m.type_vec2, 2)
        var out_world_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec3, 0)
        var out_nrm_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec3, 1)
        var out_uv_io = m.add_stage_io(STORAGE_OUTPUT, m.type_vec2, 2)

        var pos_v = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec3, pos_v, in_pos_io[1])
        var nrm_v = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec3, nrm_v, in_nrm_io[1])
        var uv_v = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec2, uv_v, in_uv_io[1])
        var time_f = m.push_float(0)

        var px = m.extract_f(pos_v, 0)
        var py = m.extract_f(pos_v, 1)
        var pz = m.extract_f(pos_v, 2)
        var input_map = Dict[String, UInt32]()
        input_map["world_pos.x"] = px
        input_map["world_pos.y"] = py
        input_map["world_pos.z"] = pz
        input_map["local_pos.x"] = px
        input_map["local_pos.y"] = py
        input_map["local_pos.z"] = pz
        input_map["normal.x"] = m.extract_f(nrm_v, 0)
        input_map["normal.y"] = m.extract_f(nrm_v, 1)
        input_map["normal.z"] = m.extract_f(nrm_v, 2)
        input_map["uv.x"] = m.extract_f(uv_v, 0)
        input_map["uv.y"] = m.extract_f(uv_v, 1)
        input_map["time"] = time_f
        input_map["instance_id"] = m.instance_index()

        var param_map = Dict[Int, UInt32]()
        for pi in range(SHADER_PARAM_MAX_FLOATS):
            param_map[pi] = m.float(self.params.values[pi])

        var empty_bufs = Dict[Int, UInt32]()
        var empty_lds_p = Dict[Int, UInt32]()
        var empty_lds_v = Dict[Int, UInt32]()
        var out_map = lower_ir_body_into_spirv(
            wpo_ir, m, input_map, param_map, empty_bufs, empty_lds_p, empty_lds_v
        )
        var dx = out_map.get("world_pos_offset.x").or_else(m.float(0.0))
        var dy = out_map.get("world_pos_offset.y").or_else(m.float(0.0))
        var dz = out_map.get("world_pos_offset.z").or_else(m.float(0.0))
        var wx = m.fadd(px, dx)
        var wy = m.fadd(py, dy)
        var wz = m.fadd(pz, dz)
        var displaced = m.vec3(wx, wy, wz)
        emit(m.code, OP_STORE, out_world_io[1], displaced)
        emit(m.code, OP_STORE, out_nrm_io[1], nrm_v)
        emit(m.code, OP_STORE, out_uv_io[1], uv_v)
        m.write_clip_position(wx, wy, wz, m.float(1.0))
        return m.finish()

    def compile_spirv_forward_alpha(self) -> List[UInt32]:
        """Lowers this `SurfaceShader`'s optimized `ShaderIrGraph` directly into a valid
        `MODEL_FRAGMENT` forward-alpha SPIR-V 1.5 shader outputting lit `(rgb, opacity)`."""
        var ir = self.compile_ir(optimize=True)
        var vrep = validate_ir(ir)
        if not vrep.valid:
            return List[UInt32]()

        var m = AaaSpirvModule(MODEL_FRAGMENT, push_words=4, enable_bindless=ir.uses_texture)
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

        var nx = m.extract_f(nrm_v, 0)
        var ny = m.extract_f(nrm_v, 1)
        var nz = m.extract_f(nrm_v, 2)
        var input_map = Dict[String, UInt32]()
        input_map["world_pos.x"] = m.extract_f(wpos_v, 0)
        input_map["world_pos.y"] = m.extract_f(wpos_v, 1)
        input_map["world_pos.z"] = m.extract_f(wpos_v, 2)
        input_map["local_pos.x"] = m.extract_f(wpos_v, 0)
        input_map["local_pos.y"] = m.extract_f(wpos_v, 1)
        input_map["local_pos.z"] = m.extract_f(wpos_v, 2)
        input_map["normal.x"] = nx
        input_map["normal.y"] = ny
        input_map["normal.z"] = nz
        input_map["uv.x"] = m.extract_f(uv_v, 0)
        input_map["uv.y"] = m.extract_f(uv_v, 1)
        input_map["view_dir.x"] = m.float(0.0)
        input_map["view_dir.y"] = m.float(0.0)
        input_map["view_dir.z"] = m.float(1.0)
        input_map["time"] = time_f
        input_map["color.x"] = m.float(1.0)
        input_map["color.y"] = m.float(1.0)
        input_map["color.z"] = m.float(1.0)
        input_map["values.x"] = m.float(0.5)
        input_map["values.y"] = m.float(0.0)
        input_map["values.z"] = m.float(1.0)
        input_map["vertex_ao"] = m.float(1.0)

        var param_map = Dict[Int, UInt32]()
        for pi in range(SHADER_PARAM_MAX_FLOATS):
            param_map[pi] = m.float(self.params.values[pi])

        var bindless_var = UInt32(0)
        var bindless_ptr_type = UInt32(0)
        if ir.uses_texture:
            var bp = m.bindless_sampled_array_2d(0, Int(BINDLESS_MAX_SLOTS))
            bindless_var = bp[0]
            bindless_ptr_type = bp[1]

        var empty_bufs = Dict[Int, UInt32]()
        var empty_lds_p = Dict[Int, UInt32]()
        var empty_lds_v = Dict[Int, UInt32]()
        var out_map = lower_ir_body_into_spirv(
            ir, m, input_map, param_map, empty_bufs, empty_lds_p, empty_lds_v, bindless_var, bindless_ptr_type
        )

        var bc_r = out_map.get("base_color.x").or_else(m.float(0.8))
        var bc_g = out_map.get("base_color.y").or_else(m.float(0.8))
        var bc_b = out_map.get("base_color.z").or_else(m.float(0.8))
        var em_r = out_map.get("emissive.x").or_else(m.float(0.0))
        var em_g = out_map.get("emissive.y").or_else(m.float(0.0))
        var em_b = out_map.get("emissive.z").or_else(m.float(0.0))
        var op_a = m.nclamp(out_map.get("opacity").or_else(m.float(1.0)), m.float(0.0), m.float(1.0))

        # Analytic directional key + hemisphere ambient shading for forward-alpha pass
        var ndl = m.nmax(
            m.fma(nx, m.float(0.35), m.fma(ny, m.float(0.85), m.fmul(nz, m.float(0.39)))),
            m.float(0.0),
        )
        var shade = m.fma(ndl, m.float(0.75), m.float(0.25))
        var out_r = m.fma(bc_r, shade, em_r)
        var out_g = m.fma(bc_g, shade, em_g)
        var out_b = m.fma(bc_b, shade, em_b)
        var frag_rgba = m.vec4(out_r, out_g, out_b, op_a)
        emit(m.code, OP_STORE, out_rgba_io[1], frag_rgba)
        return m.finish()
