"""High-Level Inline `SurfaceShader` API (`surface_shader.mojo`).

Compiles pure-Mojo `ShaderDsl` surface shaders directly into AAA Deferred VisBuffer
compute SPIR-V modules with PBR multi-lobe BSDF, VSM/RT shadows, clustered+LTC lights,
SH9+RT GI, cubemap+RT reflections, clearcoat, aerial perspective, and live hot-swap.
"""
from flint.render.spirv import MODEL_GL_COMPUTE
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS
from flint.render.aaa_visbuffer import AAA_PUSH_WORDS
from flint.render.aaa_visbuffer_shade import (
    AAA_SHADE_CLASS_CUSTOM,
    emit_visbuffer_shade_lighting_and_output,
    emit_visbuffer_shade_preamble,
)
from flint.render.material_graph import SurfaceMaterialOutputs
from flint.render.shader_dsl import (
    BindlessTex2D,
    GpuBool,
    GpuF32,
    GpuU32,
    GpuVec2,
    GpuVec3,
    ShaderDsl,
    clamp_f,
    dot,
    max_f,
    select_vec3,
    sqrt_f,
)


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

    def sample_texture(self, uv: GpuVec2, lod: GpuF32) -> GpuVec3:
        """Read this material's texture. An unbound map samples the white fallback."""
        var white = lod * Float32(0) + Float32(1)
        return select_vec3(self.has_texture, self._texture.sample_lod(self._slot, uv, lod).xyz(), GpuVec3(white, white, white))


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


struct SurfaceShader(Copyable, Movable):
    """Pure-Mojo custom surface shader compiled to SPIR-V for Flint's AAA VisBuffer pipeline."""
    var name: String
    var _eval_fn: SurfaceShaderEvalFn
    var _mat_eval_fn: SurfaceShaderMatEvalFn
    var _uses_mat_outputs: Bool

    def __init__(out self, name: String, eval_fn: SurfaceShaderEvalFn):
        self.name = name
        self._eval_fn = eval_fn
        self._mat_eval_fn = _fallback_mat_eval_fn
        self._uses_mat_outputs = False

    def __init__(out self, name: String, eval_fn: SurfaceShaderMatEvalFn):
        self.name = name
        self._eval_fn = _fallback_eval_fn
        self._mat_eval_fn = eval_fn
        self._uses_mat_outputs = True

    def compile_spirv(
        self,
        enable_ray_query: Bool = False,
        use_tile_list: Bool = True,
    ) -> List[UInt32]:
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
        ref mod = dsl.raw_module()[]
        var mb = mod.imul(pre.mat_id, mod.uint(UInt32(AAA_MATERIAL_WORDS)))
        var color = GpuVec3(dsl.mod_addr, mod.load_float(pre.b_materials, mb),
            mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(1))),
            mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(2))))
        # The standard sheen lobe is unused by custom shade programs; its signed
        # float3 carries three artist parameters without changing the GPU ABI.
        var values = GpuVec3(dsl.mod_addr,
            mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(16))),
            mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(17))),
            mod.load_float(pre.b_materials, mod.iadd(mb, mod.uint(18))))
        var slot = mod.bit_and(mod.load_word(pre.b_materials, mod.iadd(mb, mod.uint(23))), mod.uint(255))
        var inp = SurfaceShaderInputs(
            world_pos=GpuVec3(dsl.mod_addr, pre.wx, pre.wy, pre.wz),
            local_pos=GpuVec3(dsl.mod_addr, pre.cur_loc_x, pre.cur_loc_y, pre.cur_loc_z),
            normal=GpuVec3(dsl.mod_addr, pre.wn_geom[0], pre.wn_geom[1], pre.wn_geom[2]),
            uv=GpuVec2(dsl.mod_addr, pre.uv_u, pre.uv_v),
            view_dir=GpuVec3(dsl.mod_addr, pre.vx, pre.vy, pre.vz),
            time=GpuF32(dsl.mod_addr, pre.time_sec),
            color=color, values=values, has_texture=GpuBool(dsl.mod_addr, mod.ine(slot, mod.uint(255))),
            _texture=BindlessTex2D(dsl.mod_addr, pre.bindless_arr[0], pre.bindless_arr[1]),
            _slot=GpuU32(dsl.mod_addr, mod.select_u(mod.ieq(slot, mod.uint(255)), mod.uint(0), slot)),
        )
        var mat_out = (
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
            emit_iridescence=False,
            emit_sheen=False,
            emit_sss=False,
            emit_wetness=False,
            emit_parallax=False,
        )
        return dsl.finish()
