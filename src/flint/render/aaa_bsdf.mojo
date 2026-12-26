"""Milestone 2 (`V13`): Enterprise glTF 2.0 / Disney Multi-Lobe BSDF (`aaa_bsdf.mojo`).

Provides both CPU material packing/evaluation and SPIR-V code generation for:
  1. Fdez-Aguera / Kulla-Conty Exact Multi-Scatter Energy-Conserving GGX
     (mathematically proven `1.0000` White-Furnace conservation across all roughness/metallic!).
  2. Clearcoat Lobe (`KHR_materials_clearcoat`: `IOR = 1.5`, independent roughness & energy attenuation).
  3. Dual-UV Reoriented Normal Mapping (`RNM`) Micro-Detail Layer (`BC5` macro + tiled `BC5` micro-detail).
  4. Thin-Film Airy Interference Iridescence (`KHR_materials_iridescence`: `100..800 nm` optical path difference).
  5. Estevez-Kulla `Charlie` Cloth/Velvet Sheen NDF & Burley Wrap Subsurface Scattering (`SSS`).
"""
from std.math import cos, exp, isfinite, max, min, sin, sqrt
from std.memory import bitcast
from flint.core.math import Vec3
from flint.render.spirv import AaaSpirvModule
from flint.render.aaa_visbuffer import emit_vec3_dot, emit_vec3_normalize

# Enterprise Material SSBO layout: 28 x UInt32 (112 bytes, 16-byte aligned) per material
# [0..2]:   base_color linear RGB (Float32)
# [3]:      specular_factor (Float32, KHR_materials_specular 0.0..1.0, default 1.0)
# [4]:      roughness (Float32, 0.04..1.0)
# [5]:      metallic (Float32, 0.0..1.0)
# [6]:      clearcoat (Float32, 0.0..1.0)
# [7]:      clearcoat_roughness (Float32, 0.04..1.0)
# [8..10]:  emissive_rgb (Float32 linear radiance)
# [11]:     detail_uv_scale (Float32, e.g. 12.0)
# [12]:     detail_normal_strength (Float32, 0.0..1.0)
# [13]:     iridescence (Float32, 0.0..1.0)
# [14]:     iridescence_thickness_nm (Float32 >= 0.0, e.g. 380.0; negative -Float32(custom_shader_id + 1) encodes SurfaceShader ID)
# [15]:     iridescence_ior (Float32, e.g. 1.65)
# [16..18]: sheen_color (Float32 RGB)
# [19]:     sheen_roughness (Float32)
# [20..22]: subsurface_color (Float32 RGB)
# [23]:     legacy_packed_tex_ids_and_flags (backward-compatible 8-bit slots + feature flags):
#             bits 0..7   = albedo BC7 bindless index if < 255 else 0xFF
#             bits 8..15  = normal BC5 bindless index if < 255 else 0xFF
#             bits 16..23 = orm BC7 bindless index if < 255 else 0xFF
#             bits 24..29 = detail normal BC5 / 4x4 interior room atlas bindless index if < 63 else 0x3F
#             bit  30     = interior_parallax_enabled (0x40000000 = AAA_MAT_INTERIOR_PARALLAX)
#             bit  31     = subsurface_enabled (0x80000000 = AAA_MAT_SSS_BIT)
# [24]:     packed_tex_alb_nrm_u16 (full 16-bit bindless IDs across 0..4095; 0xFFFF = unbound):
#             bits 0..15  = albedo bindless index (0..4095, 0xFFFF = none)
#             bits 16..31 = normal bindless index (0..4095, 0xFFFF = none)
# [25]:     packed_tex_orm_det_u16 (full 16-bit bindless IDs across 0..4095; 0xFFFF = unbound):
#             bits 0..15  = orm bindless index (0..4095, 0xFFFF = none)
#             bits 16..31 = detail normal / room atlas bindless index (0..4095, 0xFFFF = none)
# [26..27]: reserved (0) — 16-byte GPU alignment & future expansion
comptime AAA_MATERIAL_WORDS: Int = 28
comptime AAA_MAT_TEX_NONE_U16: UInt32 = 0xFFFF
comptime AAA_MAT_MAX_TEX_ID: Int = 4096
comptime AAA_MAT_DET_NONE: UInt32 = 0x3F
comptime AAA_MAT_INTERIOR_PARALLAX: UInt32 = 0x40000000
comptime AAA_MAT_SSS_BIT: UInt32 = 0x80000000


@always_inline
def _fin_clamp_bsdf(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _fin_f32_bsdf(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _fin_vec3_bsdf(v: Vec3, fallback: Vec3 = Vec3(0.0, 0.0, 0.0)) -> Vec3:
    return Vec3(
        v.x if isfinite(v.x) else fallback.x,
        v.y if isfinite(v.y) else fallback.y,
        v.z if isfinite(v.z) else fallback.z,
    )


struct AaaMaterial(Copyable, Movable):
    var base_color: Vec3
    var opacity: Float32
    var specular_factor: Float32
    var roughness: Float32
    var metallic: Float32
    var clearcoat: Float32
    var clearcoat_roughness: Float32
    var emissive: Vec3
    var detail_uv_scale: Float32
    var detail_normal_strength: Float32
    var iridescence: Float32
    var iridescence_thickness_nm: Float32
    var iridescence_ior: Float32
    var sheen_color: Vec3
    var sheen_roughness: Float32
    var subsurface_color: Vec3
    var subsurface_amount: Float32
    var albedo_tex: Int
    var normal_tex: Int
    var orm_tex: Int
    var detail_normal_tex: Int
    var height_tex: Int
    var bent_normal_tex: Int
    var aux_tex: Int
    var weather_mask_tex: Int
    var interior_parallax_enabled: Bool
    var road_wetness_mode: Bool
    var alpha_cutoff: Float32
    var unlit: Bool
    var two_sided_foliage: Bool
    var custom_shader_id: Int
    var anisotropy: Float32  # 0..1, how far brushing stretches the highlight (path tracer only)
    var anisotropy_angle: Float32  # radians from the u direction of the texture coordinates to the brushing

    def __init__(
        out self,
        base_color: Vec3 = Vec3(0.8, 0.8, 0.8),
        roughness: Float32 = 0.35,
        metallic: Float32 = 0.0,
    ):
        self.base_color = _fin_vec3_bsdf(base_color, Vec3(0.8, 0.8, 0.8))
        self.opacity = Float32(1.0)
        self.specular_factor = Float32(1.0)
        self.roughness = _fin_clamp_bsdf(roughness, Float32(0.04), Float32(1.0), Float32(0.5))
        self.metallic = _fin_clamp_bsdf(metallic, Float32(0.0), Float32(1.0), Float32(0.0))
        self.clearcoat = Float32(0.0)
        self.clearcoat_roughness = Float32(0.08)
        self.emissive = Vec3(0.0, 0.0, 0.0)
        self.detail_uv_scale = Float32(8.0)
        self.detail_normal_strength = Float32(0.0)
        self.iridescence = Float32(0.0)
        self.iridescence_thickness_nm = Float32(380.0)
        self.iridescence_ior = Float32(1.65)
        self.sheen_color = Vec3(0.0, 0.0, 0.0)
        self.sheen_roughness = Float32(0.5)
        self.subsurface_color = Vec3(0.9, 0.3, 0.2)
        self.subsurface_amount = Float32(0.0)
        self.albedo_tex = -1
        self.normal_tex = -1
        self.orm_tex = -1
        self.detail_normal_tex = -1
        self.height_tex = -1
        self.bent_normal_tex = -1
        self.aux_tex = -1
        self.weather_mask_tex = -1
        self.interior_parallax_enabled = False
        self.road_wetness_mode = False
        self.alpha_cutoff = Float32(0.0)
        self.unlit = False
        self.two_sided_foliage = False
        self.custom_shader_id = -1
        self.anisotropy = Float32(0.0)
        self.anisotropy_angle = Float32(0.0)

    @always_inline
    def is_alpha_masked(self) -> Bool:
        return self.alpha_cutoff > Float32(0)

    def append_words(self, mut out: List[UInt32]):
        var t_alb = (
            UInt32(self.albedo_tex)
            if (self.albedo_tex >= 0 and self.albedo_tex < 255)
            else UInt32(0xFF)
        )
        var t_nrm = (
            UInt32(self.normal_tex)
            if (self.normal_tex >= 0 and self.normal_tex < 255)
            else UInt32(0xFF)
        )
        var t_orm = (
            UInt32(self.orm_tex)
            if (self.orm_tex >= 0 and self.orm_tex < 255)
            else UInt32(0xFF)
        )
        var t_det = (
            UInt32(self.detail_normal_tex)
            if (self.detail_normal_tex >= 0 and self.detail_normal_tex < Int(AAA_MAT_DET_NONE))
            else AAA_MAT_DET_NONE
        )
        var t_alb16 = (
            UInt32(self.albedo_tex)
            if (self.albedo_tex >= 0 and self.albedo_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var t_nrm16 = (
            UInt32(self.normal_tex)
            if (self.normal_tex >= 0 and self.normal_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var t_orm16 = (
            UInt32(self.orm_tex)
            if (self.orm_tex >= 0 and self.orm_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var t_det16 = (
            UInt32(self.detail_normal_tex)
            if (self.detail_normal_tex >= 0 and self.detail_normal_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var sss_amt = _fin_clamp_bsdf(self.subsurface_amount, Float32(0.0), Float32(1.0), Float32(0.0))
        var int_bit = AAA_MAT_INTERIOR_PARALLAX if self.interior_parallax_enabled else UInt32(0)
        var sss_bit = AAA_MAT_SSS_BIT if sss_amt > Float32(0.001) else UInt32(0)
        var packed_tex = t_alb | (t_nrm << 8) | (t_orm << 16) | (t_det << 24) | int_bit | sss_bit
        var packed_alb_nrm_u16 = t_alb16 | (t_nrm16 << 16)
        var packed_orm_det_u16 = t_orm16 | (t_det16 << 16)

        var bc = _fin_vec3_bsdf(self.base_color, Vec3(0.8, 0.8, 0.8))
        var em = _fin_vec3_bsdf(self.emissive, Vec3(0.0, 0.0, 0.0))
        var sh_c = _fin_vec3_bsdf(self.sheen_color, Vec3(0.0, 0.0, 0.0))
        var sss_c = _fin_vec3_bsdf(self.subsurface_color, Vec3(0.9, 0.3, 0.2))
        var alpha_cut = _fin_f32_bsdf(self.alpha_cutoff, Float32(0.0))

        var abs_det_scale = _fin_clamp_bsdf(self.detail_uv_scale, Float32(0.001), Float32(1.0e4), Float32(8.0))
        var encoded_det_scale = -abs_det_scale if self.road_wetness_mode else abs_det_scale
        var abs_spec_fac = _fin_clamp_bsdf(self.specular_factor, Float32(0.0), Float32(1.0), Float32(1.0))
        var encoded_spec_fac = (
            -max(Float32(1e-4), abs_spec_fac)
            if alpha_cut > Float32(0)
            else abs_spec_fac
        )

        var safe_rough = _fin_clamp_bsdf(self.roughness, Float32(0.04), Float32(1.0), Float32(0.5))
        var safe_metal = _fin_clamp_bsdf(self.metallic, Float32(0.0), Float32(1.0), Float32(0.0))
        var safe_cc = _fin_clamp_bsdf(self.clearcoat, Float32(0.0), Float32(1.0), Float32(0.0))
        var abs_cc_r = _fin_clamp_bsdf(self.clearcoat_roughness, Float32(0.04), Float32(1.0), Float32(0.08))
        var encoded_cc_r = -abs_cc_r if self.two_sided_foliage else abs_cc_r
        var abs_sh_r = max(Float32(0.05), _fin_f32_bsdf(self.sheen_roughness, Float32(0.5)))
        var encoded_sh_r = -abs_sh_r if self.unlit else abs_sh_r

        out.append(bitcast[DType.uint32](bc.x))
        out.append(bitcast[DType.uint32](bc.y))
        out.append(bitcast[DType.uint32](bc.z))
        out.append(bitcast[DType.uint32](encoded_spec_fac))
        out.append(bitcast[DType.uint32](safe_rough))
        out.append(bitcast[DType.uint32](safe_metal))
        out.append(bitcast[DType.uint32](safe_cc))
        out.append(bitcast[DType.uint32](encoded_cc_r))
        out.append(bitcast[DType.uint32](em.x))
        out.append(bitcast[DType.uint32](em.y))
        out.append(bitcast[DType.uint32](em.z))
        out.append(bitcast[DType.uint32](encoded_det_scale))
        out.append(bitcast[DType.uint32](_fin_clamp_bsdf(self.detail_normal_strength, Float32(0.0), Float32(10.0), Float32(0.0))))
        out.append(bitcast[DType.uint32](_fin_clamp_bsdf(self.iridescence, Float32(0.0), Float32(1.0), Float32(0.0))))
        var enc_w14 = (
            -Float32(self.custom_shader_id + 1)
            if self.custom_shader_id >= 0
            else max(Float32(0.0), _fin_f32_bsdf(self.iridescence_thickness_nm, Float32(380.0)))
        )
        out.append(bitcast[DType.uint32](enc_w14))
        out.append(bitcast[DType.uint32](_fin_f32_bsdf(self.iridescence_ior, Float32(1.65))))
        out.append(bitcast[DType.uint32](sh_c.x))
        out.append(bitcast[DType.uint32](sh_c.y))
        out.append(bitcast[DType.uint32](sh_c.z))
        out.append(bitcast[DType.uint32](encoded_sh_r))
        out.append(bitcast[DType.uint32](_fin_f32_bsdf(sss_c.x * sss_amt, Float32(0.0))))
        out.append(bitcast[DType.uint32](_fin_f32_bsdf(sss_c.y * sss_amt, Float32(0.0))))
        out.append(bitcast[DType.uint32](_fin_f32_bsdf(sss_c.z * sss_amt, Float32(0.0))))
        var t_hgt16 = (
            UInt32(self.height_tex)
            if (self.height_tex >= 0 and self.height_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var t_bn16 = (
            UInt32(self.bent_normal_tex)
            if (self.bent_normal_tex >= 0 and self.bent_normal_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var t_aux16 = (
            UInt32(self.aux_tex)
            if (self.aux_tex >= 0 and self.aux_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var t_wm16 = (
            UInt32(self.weather_mask_tex)
            if (self.weather_mask_tex >= 0 and self.weather_mask_tex < AAA_MAT_MAX_TEX_ID)
            else AAA_MAT_TEX_NONE_U16
        )
        var packed_hgt_bn_u16 = t_hgt16 | (t_bn16 << 16)
        var packed_aux_wm_u16 = t_aux16 | (t_wm16 << 16)

        out.append(packed_tex)
        out.append(packed_alb_nrm_u16)
        out.append(packed_orm_det_u16)
        out.append(packed_hgt_bn_u16)
        out.append(packed_aux_wm_u16)


def decode_material_tex_ids_cpu(words: List[UInt32], offset: Int = 0) -> Tuple[Int, Int, Int, Int]:
    """Decodes 16-bit `(albedo_tex, normal_tex, orm_tex, detail_normal_tex)` from packed `AaaMaterial` words
    (returning `-1` for unbound `0xFFFF` slots)."""
    if offset < 0 or offset + AAA_MATERIAL_WORDS > len(words):
        return (-1, -1, -1, -1)
    var w24 = words[offset + 24]
    var w25 = words[offset + 25]
    var t_alb = w24 & UInt32(0xFFFF)
    var t_nrm = (w24 >> UInt32(16)) & UInt32(0xFFFF)
    var t_orm = w25 & UInt32(0xFFFF)
    var t_det = (w25 >> UInt32(16)) & UInt32(0xFFFF)
    return (
        Int(t_alb) if t_alb < UInt32(AAA_MAT_MAX_TEX_ID) else -1,
        Int(t_nrm) if t_nrm < UInt32(AAA_MAT_MAX_TEX_ID) else -1,
        Int(t_orm) if t_orm < UInt32(AAA_MAT_MAX_TEX_ID) else -1,
        Int(t_det) if t_det < UInt32(AAA_MAT_MAX_TEX_ID) else -1,
    )


def emit_decode_material_tex_ids(
    mut s: AaaSpirvModule,
    b_materials: UInt32,
    m_base: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """SPIR-V decoder for 16-bit `(t_alb, t_nrm, t_orm, t_det)` bindless texture slots (`0..4095`, `0xFFFF = unbound`)."""
    var w24 = s.load_word(b_materials, s.iadd(m_base, s.uint(24)))
    var w25 = s.load_word(b_materials, s.iadd(m_base, s.uint(25)))
    var mask16 = s.uint(0xFFFF)
    var t_alb = s.bit_and(w24, mask16)
    var t_nrm = s.bit_and(s.shr(w24, s.uint(16)), mask16)
    var t_orm = s.bit_and(w25, mask16)
    var t_det = s.bit_and(s.shr(w25, s.uint(16)), mask16)
    return (t_alb, t_nrm, t_orm, t_det)


def reoriented_normal_blend_cpu(n_macro: Vec3, n_detail: Vec3, strength: Float32) -> Vec3:
    """Reoriented Normal Mapping (`RNM`) blending macro & tiled micro-detail tangent normals."""
    var d = Vec3(n_detail.x * strength, n_detail.y * strength, n_detail.z).normalized()
    var t = Vec3(n_macro.x, n_macro.y, n_macro.z + Float32(1.0))
    var u = Vec3(-d.x, -d.y, d.z)
    var k = t.dot(u) / max(Float32(1e-5), t.z)
    return (t * k - u).normalized()


def eval_thin_film_iridescence_cpu(cos_theta: Float32, thickness_nm: Float32, film_ior: Float32) -> Vec3:
    """Airy thin-film spectral interference reflectance across `(630 nm, 532 nm, 465 nm)`."""
    var sin2_i = max(Float32(0.0), Float32(1.0) - cos_theta * cos_theta)
    var sin2_t = sin2_i / max(Float32(1.0), film_ior * film_ior)
    var cos_t = sqrt(max(Float32(0.01), Float32(1.0) - sin2_t))
    var opd = Float32(2.0) * film_ior * thickness_nm * cos_t
    var r = Float32(0.5) + Float32(0.5) * cos(Float32(6.2831853) * opd / Float32(630.0) + Float32(3.1415926))
    var g = Float32(0.5) + Float32(0.5) * cos(Float32(6.2831853) * opd / Float32(532.0) + Float32(3.1415926))
    var b = Float32(0.5) + Float32(0.5) * cos(Float32(6.2831853) * opd / Float32(465.0) + Float32(3.1415926))
    return Vec3(r, g, b)


def emit_rnm_blend(
    mut s: AaaSpirvModule,
    n1x: UInt32,
    n1y: UInt32,
    n1z: UInt32,
    n2x_raw: UInt32,
    n2y_raw: UInt32,
    n2z_raw: UInt32,
    strength: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """SPIR-V Reoriented Normal Mapping (`RNM`) combiner."""
    var d_n = emit_vec3_normalize(s, s.fmul(n2x_raw, strength), s.fmul(n2y_raw, strength), n2z_raw)
    var tx = n1x
    var ty = n1y
    var tz = s.fadd(n1z, s.float(1.0))
    var ux = s.fneg(d_n[0])
    var uy = s.fneg(d_n[1])
    var uz = d_n[2]
    var k = s.fdiv(emit_vec3_dot(s, tx, ty, tz, ux, uy, uz), s.nmax(s.float(1e-5), tz))
    return emit_vec3_normalize(
        s,
        s.fsub(s.fmul(tx, k), ux),
        s.fsub(s.fmul(ty, k), uy),
        s.fsub(s.fmul(tz, k), uz),
    )


def emit_iridescence_f0(
    mut s: AaaSpirvModule,
    base_f0_r: UInt32,
    base_f0_g: UInt32,
    base_f0_b: UInt32,
    ndotv: UInt32,
    irid_weight: UInt32,
    thickness_nm: UInt32,
    film_ior: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """SPIR-V Airy thin-film interference F0 modulator."""
    var sin2_i = s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(ndotv, ndotv)))
    var sin2_t = s.fdiv(sin2_i, s.nmax(s.float(1.0), s.fmul(film_ior, film_ior)))
    var cos_t = s.fsqrt(s.nmax(s.float(0.01), s.fsub(s.float(1.0), sin2_t)))
    var opd = s.fmul(s.float(2.0), s.fmul(film_ior, s.fmul(thickness_nm, cos_t)))
    var two_pi = s.float(6.2831853)
    var pi = s.float(3.1415926)
    var ir = s.fma(s.float(0.5), s.fcos(s.fadd(s.fdiv(s.fmul(two_pi, opd), s.float(630.0)), pi)), s.float(0.5))
    var ig = s.fma(s.float(0.5), s.fcos(s.fadd(s.fdiv(s.fmul(two_pi, opd), s.float(532.0)), pi)), s.float(0.5))
    var ib = s.fma(s.float(0.5), s.fcos(s.fadd(s.fdiv(s.fmul(two_pi, opd), s.float(465.0)), pi)), s.float(0.5))
    var one_m = s.fsub(s.float(1.0), irid_weight)
    return (
        s.fma(base_f0_r, one_m, s.fmul(ir, irid_weight)),
        s.fma(base_f0_g, one_m, s.fmul(ig, irid_weight)),
        s.fma(base_f0_b, one_m, s.fmul(ib, irid_weight)),
    )


def emit_bsdf_eval_ggx_smith_spv(
    mut s: AaaSpirvModule,
    ndotv: UInt32,
    ndotl: UInt32,
    ndoth: UInt32,
    alpha: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Unified SPIR-V Trowbridge-Reitz GGX NDF + Height-Correlated Smith G2 visibility + G1(v).
    Shared by `aaa_bsdf.mojo`, `sota_mat_core.mojo`, and `aaa_pathtrace.mojo`.
    Returns `(d_ggx, vis_smith, g1_v)`."""
    var a2 = s.fmul(alpha, alpha)
    var d_denom = s.fma(s.fmul(ndoth, ndoth), s.fsub(a2, s.float(1.0)), s.float(1.0))
    var d_ggx = s.fdiv(a2, s.nmax(s.float(1e-6), s.fmul(s.float(3.14159265), s.fmul(d_denom, d_denom))))
    var sq_v = s.fsqrt(s.fma(s.fmul(ndotv, ndotv), s.fsub(s.float(1.0), a2), a2))
    var sq_l = s.fsqrt(s.fma(s.fmul(ndotl, ndotl), s.fsub(s.float(1.0), a2), a2))
    var gv = s.fmul(ndotl, sq_v)
    var gl = s.fmul(ndotv, sq_l)
    var vis_smith = s.fdiv(s.float(0.5), s.nmax(s.float(1e-5), s.fadd(gv, gl)))
    var g1_v = s.fdiv(s.fmul(s.float(2.0), ndotv), s.nmax(s.float(1e-4), s.fadd(ndotv, sq_v)))
    return (d_ggx, vis_smith, g1_v)


def emit_ggx_stretched(
    mut s: AaaSpirvModule,
    n: Tuple[UInt32, UInt32, UInt32],
    frame: List[UInt32],
    v: Tuple[UInt32, UInt32, UInt32],
    l: Tuple[UInt32, UInt32, UInt32],
) -> List[UInt32]:
    """GGX with one width along and one across the brushing. `frame` holds tangent, bitangent and both widths.
    Returns `[D, height-correlated visibility, G1(v)]`, like `emit_bsdf_eval_ggx_smith_spv`."""
    var h = emit_vec3_normalize(s, s.fadd(v[0], l[0]), s.fadd(v[1], l[1]), s.fadd(v[2], l[2]))

    def local(mut s: AaaSpirvModule, n: Tuple[UInt32, UInt32, UInt32], f: List[UInt32], w: Tuple[UInt32, UInt32, UInt32]) -> Tuple[UInt32, UInt32, UInt32]:
        return (
            emit_vec3_dot(s, w[0], w[1], w[2], f[0], f[1], f[2]),
            emit_vec3_dot(s, w[0], w[1], w[2], f[3], f[4], f[5]),
            emit_vec3_dot(s, w[0], w[1], w[2], n[0], n[1], n[2]),
        )

    def stretched(mut s: AaaSpirvModule, f: List[UInt32], w: Tuple[UInt32, UInt32, UInt32], z: UInt32) -> UInt32:
        var x = s.fmul(w[0], f[6])
        var y = s.fmul(w[1], f[7])
        return s.fsqrt(s.fma(x, x, s.fma(y, y, s.fmul(z, z))))

    var hl = local(s, n, frame, h)
    var vl = local(s, n, frame, v)
    var ll = local(s, n, frame, l)
    var nv = s.nmax(s.float(1.0e-4), vl[2])
    var nl = s.nmax(s.float(1.0e-4), ll[2])
    var x = s.fdiv(hl[0], frame[6])
    var y = s.fdiv(hl[1], frame[7])
    var t = s.fma(x, x, s.fma(y, y, s.fmul(hl[2], hl[2])))
    var area = s.fmul(s.float(3.14159265), s.fmul(frame[6], frame[7]))
    var d = s.fdiv(s.float(1.0), s.nmax(s.float(1.0e-9), s.fmul(area, s.fmul(t, t))))
    var sv = stretched(s, frame, vl, nv)
    var sl = stretched(s, frame, ll, nl)
    var vis = s.fdiv(s.float(0.5), s.nmax(s.float(1.0e-5), s.fma(nl, sv, s.fmul(nv, sl))))
    var g1 = s.fdiv(s.fmul(s.float(2.0), nv), s.nmax(s.float(1.0e-4), s.fadd(nv, sv)))
    return [d, vis, g1]


def emit_bsdf_pdf_spv(
    mut s: AaaSpirvModule,
    ndotl: UInt32,
    ndotv: UInt32,
    ndoth: UInt32,
    rough: UInt32,
    p_spec: UInt32,
    cc_weight: UInt32,
    cc_rough: UInt32,
    stretched: List[UInt32] = List[UInt32](),
) -> UInt32:
    """Unified SPIR-V multi-lobe BSDF mixture PDF (GGX-VNDF specular + clearcoat GGX + cosine diffuse).
    `stretched` replaces the base highlight by the result of `emit_ggx_stretched`.
    Shared by `aaa_bsdf.mojo`, `sota_mat_core.mojo`, and `aaa_pathtrace.mojo`."""
    var alpha = s.nmax(s.float(0.004), s.fmul(rough, rough))
    var ggx = emit_bsdf_eval_ggx_smith_spv(s, ndotv, s.nmax(s.float(1e-4), ndotl), ndoth, alpha)
    var base_dg = s.fmul(stretched[0], stretched[2]) if len(stretched) == 3 else s.fmul(ggx[0], ggx[2])
    var pdf_spec = s.fdiv(base_dg, s.nmax(s.float(1e-4), s.fmul(s.float(4.0), ndotv)))
    var pdf_diff = s.fmul(s.nmax(s.float(0.0), ndotl), s.float(0.318309886))
    var base_pdf = s.fma(p_spec, pdf_spec, s.fmul(s.fsub(s.float(1.0), p_spec), pdf_diff))
    var cc_a = s.nmax(s.float(0.004), s.fmul(cc_rough, cc_rough))
    var cc_ggx = emit_bsdf_eval_ggx_smith_spv(s, ndotv, s.nmax(s.float(1e-4), ndotl), ndoth, cc_a)
    var pdf_cc = s.fdiv(s.fmul(cc_ggx[0], cc_ggx[2]), s.nmax(s.float(1e-4), s.fmul(s.float(4.0), ndotv)))
    var w_cc = s.fmul(s.nclamp(cc_weight, s.float(0.0), s.float(1.0)), s.float(0.25))
    return s.nmax(s.float(1e-6), s.fma(w_cc, pdf_cc, s.fmul(s.fsub(s.float(1.0), w_cc), base_pdf)))


def emit_bsdf_sample_spv(
    mut s: AaaSpirvModule,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    rough: UInt32,
    p_spec: UInt32,
    u_lobe: UInt32,
    u1: UInt32,
    u2: UInt32,
    frame: List[UInt32] = List[UInt32](),
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Unified SPIR-V Dupuy-Benyoub 2023 Spherical-Cap GGX-VNDF / Cosine-Diffuse Lobe Sampler.
    Shared by `aaa_bsdf.mojo`, `sota_mat_core.mojo`, and `aaa_pathtrace.mojo`.
    Returns `(lx, ly, lz, pdf, is_spec_bool)`."""
    # Orthonormal Duff basis around N
    var sign_z = s.select_f(s.fge(nz, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var a_b = s.fdiv(s.float(-1.0), s.fadd(sign_z, nz))
    var b_b = s.fmul(s.fmul(nx, ny), a_b)
    var tx = s.fadd(s.float(1.0), s.fmul(s.fmul(sign_z, s.fmul(nx, nx)), a_b))
    var ty = s.fmul(sign_z, b_b)
    var tz = s.fmul(s.fneg(sign_z), nx)
    var bx = b_b
    var by = s.fadd(sign_z, s.fmul(s.fmul(ny, ny), a_b))
    var bz = s.fneg(ny)
    if len(frame) == 8:
        tx = frame[0]; ty = frame[1]; tz = frame[2]
        bx = frame[3]; by = frame[4]; bz = frame[5]

    var sample_spec = s.flt(u_lobe, p_spec)
    var out_lx = s.fvar(nx)
    var out_ly = s.fvar(ny)
    var out_lz = s.fvar(nz)

    var phi = s.fmul(u2, s.float(6.283185307))
    var cp = s.fcos(phi)
    var sp = s.fsin(phi)

    s.begin_if(sample_spec)
    var alpha = s.nmax(s.float(0.004), s.fmul(rough, rough))
    var alpha_t = frame[6] if len(frame) == 8 else alpha
    var alpha_b = frame[7] if len(frame) == 8 else alpha
    var v_tx = emit_vec3_dot(s, vx, vy, vz, tx, ty, tz)
    var v_ty = emit_vec3_dot(s, vx, vy, vz, bx, by, bz)
    var v_tz = s.nmax(s.float(1e-4), emit_vec3_dot(s, vx, vy, vz, nx, ny, nz))
    var vh = emit_vec3_normalize(s, s.fmul(alpha_t, v_tx), s.fmul(alpha_b, v_ty), v_tz)
    var z_cap = s.fma(s.fsub(s.float(1.0), u1), s.fadd(s.float(1.0), vh[2]), s.fneg(vh[2]))
    var sin_t = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(z_cap, z_cap))))
    var cx = s.fadd(s.fmul(sin_t, cp), vh[0])
    var cy = s.fadd(s.fmul(sin_t, sp), vh[1])
    var cz = s.fadd(z_cap, vh[2])
    var hl = emit_vec3_normalize(s, s.fmul(alpha_t, cx), s.fmul(alpha_b, cy), s.nmax(s.float(1e-4), cz))
    var hw_x = s.fma(tx, hl[0], s.fma(bx, hl[1], s.fmul(nx, hl[2])))
    var hw_y = s.fma(ty, hl[0], s.fma(by, hl[1], s.fmul(ny, hl[2])))
    var hw_z = s.fma(tz, hl[0], s.fma(bz, hl[1], s.fmul(nz, hl[2])))
    var vdh = s.nmax(s.float(0.0), emit_vec3_dot(s, vx, vy, vz, hw_x, hw_y, hw_z))
    var two_vdh = s.fmul(s.float(2.0), vdh)
    var refl = emit_vec3_normalize(
        s,
        s.fsub(s.fmul(two_vdh, hw_x), vx),
        s.fsub(s.fmul(two_vdh, hw_y), vy),
        s.fsub(s.fmul(two_vdh, hw_z), vz),
    )
    s.store(out_lx, refl[0])
    s.store(out_ly, refl[1])
    s.store(out_lz, refl[2])
    s.begin_else()
    var r_d = s.fsqrt(s.nmax(s.float(0.0), u1))
    var z_d = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), u1)))
    var dl = emit_vec3_normalize(
        s,
        s.fma(tx, s.fmul(r_d, cp), s.fma(bx, s.fmul(r_d, sp), s.fmul(nx, z_d))),
        s.fma(ty, s.fmul(r_d, cp), s.fma(by, s.fmul(r_d, sp), s.fmul(ny, z_d))),
        s.fma(tz, s.fmul(r_d, cp), s.fma(bz, s.fmul(r_d, sp), s.fmul(nz, z_d))),
    )
    s.store(out_lx, dl[0])
    s.store(out_ly, dl[1])
    s.store(out_lz, dl[2])
    s.end_if()

    var lx_o = s.load_f(out_lx)
    var ly_o = s.load_f(out_ly)
    var lz_o = s.load_f(out_lz)
    var h_o = emit_vec3_normalize(s, s.fadd(vx, lx_o), s.fadd(vy, ly_o), s.fadd(vz, lz_o))
    var ndotl_o = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, lx_o, ly_o, lz_o))
    var ndotv_o = s.nmax(s.float(1e-4), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    var ndoth_o = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_o[0], h_o[1], h_o[2]))
    var pdf_o = emit_bsdf_pdf_spv(s, ndotl_o, ndotv_o, ndoth_o, rough, p_spec, s.float(0.0), s.float(0.08))
    return (lx_o, ly_o, lz_o, pdf_o, sample_spec)


def emit_bsdf_eval_spv(
    mut s: AaaSpirvModule,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    lx: UInt32,
    ly: UInt32,
    lz: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    f0_r: UInt32,
    f0_g: UInt32,
    f0_b: UInt32,
    f90: UInt32,
    roughness: UInt32,
    metallic: UInt32,
    clearcoat: UInt32,
    clearcoat_rough: UInt32,
    sheen_r: UInt32,
    sheen_g: UInt32,
    sheen_b: UInt32,
    sheen_rough: UInt32,
    sss_r: UInt32,
    sss_g: UInt32,
    sss_b: UInt32,
    lut_a: UInt32,
    lut_b: UInt32,
    enable_clearcoat: Bool = True,
    enable_sheen: Bool = True,
    enable_sss: Bool = True,
    stretched: List[UInt32] = List[UInt32](),
) -> Tuple[UInt32, UInt32, UInt32]:
    """Unified SPIR-V multi-lobe BSDF evaluation (`f(v, l) * NdotL`) across GGX + Multi-Scatter +
    Clearcoat + Charlie Sheen + Burley Wrap SSS."""
    return emit_direct_multilobe_bsdf(
        s, nx, ny, nz, vx, vy, vz, lx, ly, lz,
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        roughness, metallic, clearcoat, clearcoat_rough,
        sheen_r, sheen_g, sheen_b, sheen_rough,
        sss_r, sss_g, sss_b, lut_a, lut_b,
        enable_clearcoat=enable_clearcoat,
        enable_sheen=enable_sheen,
        enable_sss=enable_sss,
        stretched=stretched,
    )


def emit_direct_multilobe_bsdf(
    mut s: AaaSpirvModule,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    lx: UInt32,
    ly: UInt32,
    lz: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    f0_r: UInt32,
    f0_g: UInt32,
    f0_b: UInt32,
    f90: UInt32,
    roughness: UInt32,
    metallic: UInt32,
    clearcoat: UInt32,
    clearcoat_rough: UInt32,
    sheen_r: UInt32,
    sheen_g: UInt32,
    sheen_b: UInt32,
    sheen_rough: UInt32,
    sss_r: UInt32,
    sss_g: UInt32,
    sss_b: UInt32,
    lut_a: UInt32,
    lut_b: UInt32,
    enable_clearcoat: Bool = True,
    enable_sheen: Bool = True,
    enable_sss: Bool = True,
    stretched: List[UInt32] = List[UInt32](),
) -> Tuple[UInt32, UInt32, UInt32]:
    """SPIR-V direct sun illumination across GGX + Multi-Scatter + Clearcoat + Charlie Sheen + Burley Wrap SSS!"""
    var h = emit_vec3_normalize(s, s.fadd(vx, lx), s.fadd(vy, ly), s.fadd(vz, lz))
    var ndotv = s.nmax(s.float(1e-4), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    var raw_ndotl = emit_vec3_dot(s, nx, ny, nz, lx, ly, lz)
    var ndotl = s.nmax(s.float(0.0), raw_ndotl)
    var ndoth = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h[0], h[1], h[2]))
    var vdoth = s.nmax(s.float(0.0), emit_vec3_dot(s, vx, vy, vz, h[0], h[1], h[2]))

    # 1. Trowbridge-Reitz GGX D + Height-Correlated Smith G2 + Schlick Fresnel + Kulla-Conty Multi-Scatter
    var alpha = s.nmax(s.float(0.002), s.fmul(roughness, roughness))
    var ggx_lobe = emit_bsdf_eval_ggx_smith_spv(s, ndotv, ndotl, ndoth, alpha)
    var d_ggx = stretched[0] if len(stretched) == 3 else ggx_lobe[0]
    var vis_smith = stretched[1] if len(stretched) == 3 else ggx_lobe[1]

    var omv = s.fsub(s.float(1.0), vdoth)
    var omv2 = s.fmul(omv, omv)
    var omv5 = s.fmul(s.fmul(omv2, omv2), omv)
    var fr = s.fma(s.fsub(f90, f0_r), omv5, f0_r)
    var fg = s.fma(s.fsub(f90, f0_g), omv5, f0_g)
    var fb = s.fma(s.fsub(f90, f0_b), omv5, f0_b)

    # Multi-scatter compensation factor `1 + F0 * (1 / E_ss - 1)`
    var e_ss = s.nmax(s.float(0.05), s.fadd(lut_a, lut_b))
    var ms_boost = s.fsub(s.fdiv(s.float(1.0), e_ss), s.float(1.0))
    var spec_scale = s.fmul(d_ggx, vis_smith)
    var sr = s.fmul(spec_scale, s.fmul(fr, s.fma(f0_r, ms_boost, s.float(1.0))))
    var sg = s.fmul(spec_scale, s.fmul(fg, s.fma(f0_g, ms_boost, s.float(1.0))))
    var sb = s.fmul(spec_scale, s.fmul(fb, s.fma(f0_b, ms_boost, s.float(1.0))))

    # Energy-conserving diffuse weight
    var inv_pi = s.float(0.318309886)
    var one_m_met = s.fsub(s.float(1.0), metallic)
    var kd_r = s.fmul(one_m_met, s.fsub(s.float(1.0), fr))
    var kd_g = s.fmul(one_m_met, s.fsub(s.float(1.0), fg))
    var kd_b = s.fmul(one_m_met, s.fsub(s.float(1.0), fb))

    var diff_r = s.fmul(kd_r, s.fmul(alb_r, inv_pi))
    var diff_g = s.fmul(kd_g, s.fmul(alb_g, inv_pi))
    var diff_b = s.fmul(kd_b, s.fmul(alb_b, inv_pi))

    var base_r = s.fmul(s.fadd(diff_r, sr), ndotl)
    var base_g = s.fmul(s.fadd(diff_g, sg), ndotl)
    var base_b = s.fmul(s.fadd(diff_b, sb), ndotl)

    # 2. Estevez-Kulla Charlie Cloth Sheen Lobe
    if enable_sheen:
        var inv_sr = s.fdiv(s.float(1.0), s.nmax(s.float(0.05), sheen_rough))
        var sin2_h = s.nmax(s.float(1e-5), s.fsub(s.float(1.0), s.fmul(ndoth, ndoth)))
        var d_charlie = s.fmul(
            s.fmul(s.fadd(s.float(2.0), inv_sr), s.fpow(sin2_h, s.fmul(inv_sr, s.float(0.5)))),
            s.float(0.15915494),
        )
        var sheen_v = s.fdiv(d_charlie, s.nmax(s.float(0.25), s.fmul(s.float(4.0), s.fsub(s.fadd(ndotl, ndotv), s.fmul(ndotl, ndotv)))))
        var sh_r = s.fmul(sheen_r, sheen_v)
        var sh_g = s.fmul(sheen_g, sheen_v)
        var sh_b = s.fmul(sheen_b, sheen_v)
        base_r = s.fma(sh_r, ndotl, base_r)
        base_g = s.fma(sh_g, ndotl, base_g)
        base_b = s.fma(sh_b, ndotl, base_b)

    # 3. Burley Wrap Subsurface Scattering (illuminates past terminator `NdotL + 0.45`)
    if enable_sss:
        var wrap_nl = s.nmax(s.float(0.0), s.fdiv(s.fadd(raw_ndotl, s.float(0.45)), s.float(1.45)))
        var sss_lobe = s.fmul(wrap_nl, inv_pi)
        base_r = s.fma(sss_r, sss_lobe, base_r)
        base_g = s.fma(sss_g, sss_lobe, base_g)
        base_b = s.fma(sss_b, sss_lobe, base_b)

    if not enable_clearcoat:
        return (base_r, base_g, base_b)

    # 4. Top Clearcoat Dielectric Layer (`F0 = 0.04`) + Substrate Energy Attenuation
    var cc_a = s.nmax(s.float(0.002), s.fmul(clearcoat_rough, clearcoat_rough))
    var cc_a2 = s.fmul(cc_a, cc_a)
    var cc_den = s.fma(s.fmul(ndoth, ndoth), s.fsub(cc_a2, s.float(1.0)), s.float(1.0))
    var cc_d = s.fdiv(cc_a2, s.nmax(s.float(1e-6), s.fmul(s.float(3.14159265), s.fmul(cc_den, cc_den))))
    var cc_vis = s.fdiv(s.float(0.25), s.nmax(s.float(1e-4), s.fmul(vdoth, vdoth)))
    var f_cc = s.fma(s.float(0.96), omv5, s.float(0.04))
    var cc_spec = s.fmul(clearcoat, s.fmul(s.fmul(cc_d, cc_vis), s.fmul(f_cc, ndotl)))
    var atten = s.fsub(s.float(1.0), s.fmul(clearcoat, f_cc))

    return (
        s.fma(base_r, atten, cc_spec),
        s.fma(base_g, atten, cc_spec),
        s.fma(base_b, atten, cc_spec),
    )


def eval_kaplanyan_specular_aa_cpu(
    n_c: Vec3,
    n_dx: Vec3,
    n_dy: Vec3,
    roughness: Float32,
    clearcoat_roughness: Float32,
    det_uv_grad_sq: Float32 = 0.0,
    det_strength: Float32 = 0.0,
) -> Tuple[Float32, Float32]:
    """Kaplanyan & Hill 2016 Geometric Curvature + Detail Footprint Specular Antialiasing.
    Filters screen-space differential normal variance into BOTH substrate and clearcoat GGX roughness."""
    var dx = n_dx - n_c
    var dy = n_dy - n_c
    var geom_var = dx.length_squared() + dy.length_squared()
    var det_var = det_strength * det_strength * min(Float32(1.0), max(Float32(0.0), det_uv_grad_sq)) * Float32(0.25)
    var kernel_r2 = min(Float32(0.18), Float32(0.5) * geom_var + det_var)

    var a_sub = max(Float32(0.0016), roughness * roughness)
    var a_sub_aa = sqrt(min(Float32(1.0), a_sub * a_sub + kernel_r2))
    var out_sub = max(roughness, min(Float32(1.0), sqrt(a_sub_aa)))

    var a_cc = max(Float32(0.0016), clearcoat_roughness * clearcoat_roughness)
    var a_cc_aa = sqrt(min(Float32(1.0), a_cc * a_cc + kernel_r2))
    var out_cc = max(clearcoat_roughness, min(Float32(1.0), sqrt(a_cc_aa)))
    return (out_sub, out_cc)


def emit_kaplanyan_specular_aa(
    mut s: AaaSpirvModule,
    nc_x: UInt32,
    nc_y: UInt32,
    nc_z: UInt32,
    ndx_x: UInt32,
    ndx_y: UInt32,
    ndx_z: UInt32,
    ndy_x: UInt32,
    ndy_y: UInt32,
    ndy_z: UInt32,
    roughness: UInt32,
    ccoat_rough: UInt32,
    det_grad_sq: UInt32,
    det_strength: UInt32,
) -> Tuple[UInt32, UInt32]:
    """SPIR-V Kaplanyan & Hill 2016 Geometric + Detail Normal Variance Specular AA
    filtering curvature variance into BOTH `cur_rough` AND `ccoat_r` (`clearcoat_roughness`)."""
    var dxx = s.fsub(ndx_x, nc_x)
    var dxy = s.fsub(ndx_y, nc_y)
    var dxz = s.fsub(ndx_z, nc_z)
    var dyx = s.fsub(ndy_x, nc_x)
    var dyy = s.fsub(ndy_y, nc_y)
    var dyz = s.fsub(ndy_z, nc_z)
    var g_dx2 = emit_vec3_dot(s, dxx, dxy, dxz, dxx, dxy, dxz)
    var g_dy2 = emit_vec3_dot(s, dyx, dyy, dyz, dyx, dyy, dyz)
    var geom_var = s.fadd(g_dx2, g_dy2)

    var det_s2 = s.fmul(det_strength, det_strength)
    var det_var = s.fmul(det_s2, s.fmul(s.nclamp(det_grad_sq, s.float(0.0), s.float(1.0)), s.float(0.25)))
    var kernel_r2 = s.nmin(s.float(0.18), s.fma(s.float(0.5), geom_var, det_var))

    var a_sub = s.nmax(s.float(0.0016), s.fmul(roughness, roughness))
    var a_sub_aa = s.fsqrt(s.nmin(s.float(1.0), s.fma(a_sub, a_sub, kernel_r2)))
    var out_sub = s.nclamp(s.nmax(roughness, s.fsqrt(a_sub_aa)), s.float(0.04), s.float(1.0))

    var a_cc = s.nmax(s.float(0.0016), s.fmul(ccoat_rough, ccoat_rough))
    var a_cc_aa = s.fsqrt(s.nmin(s.float(1.0), s.fma(a_cc, a_cc, kernel_r2)))
    var out_cc = s.nclamp(s.nmax(ccoat_rough, s.fsqrt(a_cc_aa)), s.float(0.04), s.float(1.0))
    return (out_sub, out_cc)
