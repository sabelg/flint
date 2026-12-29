"""Leaf Stage Material & Texture Upload Target Contracts (`flint.render.stage_material`).

Kept free of `flint.sketch.*` and `flint.procedural.*` imports so both `flint.procedural.textures`
and `flint.sketch.stage` can share `StageMaterial`, `STAGE_MAT_*`, and `TextureUploadTarget`
with zero circular imports.
"""
from std.collections import List
from std.math import isfinite, max, min
from flint.assets.image import srgb_u8_to_linear
from flint.core.math import Vec3
from flint.core.serial import BlobWriter, fnv64
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.material_graph import (
    MAT_FLAG_ALPHA_BLEND,
    MAT_FLAG_CLEARCOAT,
    MAT_FLAG_EMISSIVE_BLOOM,
    MAT_FLAG_IRIDESCENCE,
    MAT_FLAG_ROAD_WETNESS,
    MAT_FLAG_SHEEN,
    MAT_FLAG_SUBSURFACE,
    MaterialAsset,
)
from flint.render.shader_dsl import ShaderParamBlock
from flint.render.surface_shader import SurfaceShader

comptime STAGE_MAT_PBR: Int = 0
comptime STAGE_MAT_GLASS: Int = 1
comptime STAGE_MAT_CEL: Int = 2
comptime STAGE_MAT_SURFACE_SHADER: Int = 3


trait TextureUploadTarget:
    """Target capable of uploading procedural `0xAARRGGBB` canvases to bindless GPU slots (`0..254`)."""

    def upload_procedural_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        ...


def hex_to_linear(argb: UInt32) -> Vec3:
    """Converts a packed sRGB `0xAARRGGBB` (or `0xRRGGBB`) hex color into linear RGB."""
    return Vec3(
        srgb_u8_to_linear(Int((argb >> 16) & 0xFF)),
        srgb_u8_to_linear(Int((argb >> 8) & 0xFF)),
        srgb_u8_to_linear(Int(argb & 0xFF)),
    )


struct StageMaterial(Copyable, Movable):
    """Unified creative material descriptor across PBR, emissive, refractive glass, cel/toon, and custom shaders."""
    var kind: Int
    var asset: MaterialAsset
    var glass_params: AaaGlassParams
    var cel_params: AaaCelParams
    var shader_name: String
    var shader_id: Int
    var mat_id: Int
    var mat_stage_uid: UInt64
    var pending_albedo_px: List[UInt32]
    var pending_albedo_w: Int
    var pending_albedo_h: Int
    var pending_normal_px: List[UInt32]
    var pending_normal_w: Int
    var pending_normal_h: Int
    var pending_orm_px: List[UInt32]
    var pending_orm_w: Int
    var pending_orm_h: Int
    var pending_emissive_px: List[UInt32]
    var pending_emissive_w: Int
    var pending_emissive_h: Int
    var pending_bent_normal_px: List[UInt32]
    var pending_bent_normal_w: Int
    var pending_bent_normal_h: Int
    var pending_aux_px: List[UInt32]
    var pending_aux_w: Int
    var pending_aux_h: Int
    var pending_heights: List[Float32]
    var pending_heights_w: Int
    var pending_heights_h: Int
    var pending_weather_mask_px: List[UInt32]
    var pending_weather_mask_w: Int
    var pending_weather_mask_h: Int
    var ior: Float32
    var projection: String
    var pending_shader_spv: List[UInt32]
    var pending_shader_spv_rt: List[UInt32]
    var pending_shader_glsl: String
    var pending_shader_wgsl: String
    var shader_params: ShaderParamBlock
    var has_shader_params: Bool

    def __init__(out self):
        self.kind = STAGE_MAT_PBR
        self.asset = MaterialAsset(base_color=Vec3(0.8, 0.8, 0.8), roughness=0.45, metallic=0.0)
        self.glass_params = AaaGlassParams(0)
        self.cel_params = AaaCelParams()
        self.shader_name = String()
        self.shader_id = -1
        self.mat_id = -1
        self.mat_stage_uid = UInt64(0)
        self.pending_albedo_px = List[UInt32]()
        self.pending_albedo_w = 0
        self.pending_albedo_h = 0
        self.pending_normal_px = List[UInt32]()
        self.pending_normal_w = 0
        self.pending_normal_h = 0
        self.pending_orm_px = List[UInt32]()
        self.pending_orm_w = 0
        self.pending_orm_h = 0
        self.pending_emissive_px = List[UInt32]()
        self.pending_emissive_w = 0
        self.pending_emissive_h = 0
        self.pending_bent_normal_px = List[UInt32]()
        self.pending_bent_normal_w = 0
        self.pending_bent_normal_h = 0
        self.pending_aux_px = List[UInt32]()
        self.pending_aux_w = 0
        self.pending_aux_h = 0
        self.pending_heights = List[Float32]()
        self.pending_heights_w = 0
        self.pending_heights_h = 0
        self.pending_weather_mask_px = List[UInt32]()
        self.pending_weather_mask_w = 0
        self.pending_weather_mask_h = 0
        self.ior = Float32(1.5)
        self.projection = String("uv")
        self.pending_shader_spv = List[UInt32]()
        self.pending_shader_spv_rt = List[UInt32]()
        self.pending_shader_glsl = String()
        self.pending_shader_wgsl = String()
        self.shader_params = ShaderParamBlock()
        self.has_shader_params = False

    def __init__(out self, asset: MaterialAsset):
        self.kind = STAGE_MAT_PBR
        self.asset = asset.copy()
        self.glass_params = AaaGlassParams(0)
        self.cel_params = AaaCelParams()
        self.shader_name = String()
        self.shader_id = -1
        self.mat_id = -1
        self.mat_stage_uid = UInt64(0)
        self.pending_albedo_px = List[UInt32]()
        self.pending_albedo_w = 0
        self.pending_albedo_h = 0
        self.pending_normal_px = List[UInt32]()
        self.pending_normal_w = 0
        self.pending_normal_h = 0
        self.pending_orm_px = List[UInt32]()
        self.pending_orm_w = 0
        self.pending_orm_h = 0
        self.pending_emissive_px = List[UInt32]()
        self.pending_emissive_w = 0
        self.pending_emissive_h = 0
        self.pending_bent_normal_px = List[UInt32]()
        self.pending_bent_normal_w = 0
        self.pending_bent_normal_h = 0
        self.pending_aux_px = List[UInt32]()
        self.pending_aux_w = 0
        self.pending_aux_h = 0
        self.pending_heights = List[Float32]()
        self.pending_heights_w = 0
        self.pending_heights_h = 0
        self.pending_weather_mask_px = List[UInt32]()
        self.pending_weather_mask_w = 0
        self.pending_weather_mask_h = 0
        self.ior = Float32(1.5)
        self.projection = String("uv")
        self.pending_shader_spv = List[UInt32]()
        self.pending_shader_spv_rt = List[UInt32]()
        self.pending_shader_glsl = String()
        self.pending_shader_wgsl = String()
        self.shader_params = ShaderParamBlock()
        self.has_shader_params = False

    @staticmethod
    def from_asset(asset: MaterialAsset) -> StageMaterial:
        return StageMaterial(asset)

    @staticmethod
    def pbr(
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
        roughness: Float32 = 0.45,
        metallic: Float32 = 0.0,
        clearcoat: Float32 = 0.0,
        opacity: Float32 = 1.0,
    ) -> StageMaterial:
        var ma = MaterialAsset(base_color=color, roughness=roughness, metallic=metallic)
        var cc = max(Float32(0.0), min(Float32(1.0), clearcoat)) if isfinite(clearcoat) else Float32(0.0)
        if cc > Float32(0.001):
            ma.clearcoat = cc
            ma.flags |= MAT_FLAG_CLEARCOAT
        var op = max(Float32(0.0), min(Float32(1.0), opacity)) if isfinite(opacity) else Float32(1.0)
        ma.opacity = op
        if op < Float32(0.999):
            ma.flags |= MAT_FLAG_ALPHA_BLEND
        return StageMaterial(ma)

    @staticmethod
    def pbr_hex(
        argb: UInt32,
        roughness: Float32 = 0.45,
        metallic: Float32 = 0.0,
        clearcoat: Float32 = 0.0,
    ) -> StageMaterial:
        return StageMaterial.pbr(
            color=hex_to_linear(argb),
            roughness=roughness,
            metallic=metallic,
            clearcoat=clearcoat,
        )

    @staticmethod
    def emissive(color: Vec3, intensity: Float32 = 4.0) -> StageMaterial:
        var safe_c = Vec3(
            max(Float32(0.0), min(Float32(1e6), color.x)) if isfinite(color.x) else Float32(1.0),
            max(Float32(0.0), min(Float32(1e6), color.y)) if isfinite(color.y) else Float32(1.0),
            max(Float32(0.0), min(Float32(1e6), color.z)) if isfinite(color.z) else Float32(1.0),
        )
        var inten = max(Float32(0.0), min(Float32(1e6), intensity)) if isfinite(intensity) else Float32(1.0)
        var ma = MaterialAsset(
            base_color=Vec3(
                min(Float32(1.0), safe_c.x * Float32(0.25)),
                min(Float32(1.0), safe_c.y * Float32(0.25)),
                min(Float32(1.0), safe_c.z * Float32(0.25)),
            ),
            roughness=0.35,
            metallic=0.0,
        )
        ma.emissive = safe_c * inten
        ma.flags |= MAT_FLAG_EMISSIVE_BLOOM
        return StageMaterial(ma)

    @staticmethod
    def glass(
        tint: Vec3 = Vec3(0.92, 0.98, 1.0),
        roughness: Float32 = 0.04,
        ior: Float32 = 1.5,
        opacity: Float32 = 0.08,
        density: Float32 = 0.6,
        dispersion: Float32 = 0.0,
        scatter: Float32 = 0.0,
        scatter_forward: Float32 = 0.0,
    ) -> StageMaterial:
        var out = StageMaterial()
        out.kind = STAGE_MAT_GLASS
        out.glass_params = AaaGlassParams(
            material_id=0,
            ior=ior,
            tint=tint,
            opacity=opacity,
            density=density,
            roughness=roughness,
            dispersion=dispersion,
            scatter=scatter,
            scatter_forward=scatter_forward,
        )
        out.asset = MaterialAsset(base_color=out.glass_params.tint, roughness=out.glass_params.roughness, metallic=0.0)
        out.asset.opacity = max(Float32(0.25), min(Float32(1.0), out.glass_params.opacity))
        return out^

    @staticmethod
    def from_glass(glass_params: AaaGlassParams) -> StageMaterial:
        var out = StageMaterial()
        out.kind = STAGE_MAT_GLASS
        out.glass_params = glass_params.copy()
        out.asset = MaterialAsset(
            base_color=glass_params.tint,
            roughness=glass_params.roughness,
            metallic=0.0,
        )
        out.asset.opacity = max(Float32(0.25), min(Float32(1.0), glass_params.opacity))
        return out^

    @staticmethod
    def from_glass(glass_params: AaaGlassParams, mat: MaterialAsset) -> StageMaterial:
        var out = StageMaterial(mat)
        out.kind = STAGE_MAT_GLASS
        out.glass_params = glass_params.copy()
        return out^

    @staticmethod
    def cel(
        color: Vec3 = Vec3(0.85, 0.35, 0.25),
        shadow_tint: Vec3 = Vec3(0.45, 0.32, 0.42),
        rim_color: Vec3 = Vec3(0.55, 0.65, 0.85),
        outline_px: Float32 = 2.0,
        outline_color: Vec3 = Vec3(0.018, 0.014, 0.020),
        roughness: Float32 = 0.55,
    ) -> StageMaterial:
        var out = StageMaterial()
        out.kind = STAGE_MAT_CEL
        out.asset = MaterialAsset(base_color=color, roughness=roughness, metallic=0.0)
        out.cel_params = AaaCelParams(
            material_id=0,
            sss_shadow_tint=shadow_tint,
            rim_color=rim_color,
            outline_width_px=outline_px,
            outline_color=outline_color,
        )
        return out^

    @staticmethod
    def from_cel(cel_params: AaaCelParams, mat: MaterialAsset = MaterialAsset()) -> StageMaterial:
        var out = StageMaterial(mat)
        out.kind = STAGE_MAT_CEL
        out.cel_params = cel_params.copy()
        return out^

    @staticmethod
    def toon(
        color: Vec3 = Vec3(0.85, 0.35, 0.25),
        shadow_tint: Vec3 = Vec3(0.45, 0.32, 0.42),
        rim_color: Vec3 = Vec3(0.55, 0.65, 0.85),
        outline_px: Float32 = 2.0,
        outline_color: Vec3 = Vec3(0.018, 0.014, 0.020),
        roughness: Float32 = 0.55,
    ) -> StageMaterial:
        return StageMaterial.cel(
            color=color,
            shadow_tint=shadow_tint,
            rim_color=rim_color,
            outline_px=outline_px,
            outline_color=outline_color,
            roughness=roughness,
        )

    @staticmethod
    def surface_shader(
        shader: SurfaceShader, color: Vec3 = Vec3(0.8, 0.8, 0.8),
        values: Vec3 = Vec3(), texture: Int = -1,
        params: ShaderParamBlock = ShaderParamBlock(),
    ) -> StageMaterial:
        var out = StageMaterial()
        out.kind = STAGE_MAT_SURFACE_SHADER
        out.asset.base_color = color
        out.asset.sheen_color = values
        out.asset.set_albedo_slot(texture)
        out.shader_name = shader.name
        out.pending_shader_spv = shader.compile_spirv(enable_ray_query=False, use_tile_list=True)
        out.pending_shader_spv_rt = shader.compile_spirv(enable_ray_query=True, use_tile_list=True)
        out.pending_shader_glsl = shader.compile_glsl_es300(include_version_header=False)
        out.pending_shader_wgsl = shader.compile_wgsl()
        if params.used_floats > 0:
            out.shader_params = params.copy()
            out.has_shader_params = True
        else:
            var extracted = shader.extract_params()
            if extracted.used_floats > 0:
                out.shader_params = extracted^
                out.has_shader_params = True
        return out^

    def apply_pbr_physical_metadata(
        mut self,
        ior: Float32 = 1.5,
        projection: String = "uv",
        wetness: Float32 = 0.0,
        sheen: Float32 = 0.0,
        subsurface: Float32 = 0.0,
        iridescence: Float32 = 0.0,
        iridescence_thickness_nm: Float32 = 420.0,
    ):
        """Forwards dielectric IOR, projection mode, wetness, sheen, SSS, and iridescence into `MaterialAsset`."""
        var safe_ior = max(Float32(1.0), min(Float32(3.0), ior)) if isfinite(ior) else Float32(1.5)
        self.ior = safe_ior
        self.projection = projection if projection.byte_length() > 0 else String("uv")
        # Physical dielectric Fresnel F0 = ((n - 1) / (n + 1))^2 normalized to F0(1.5) = 0.04
        var ratio = (safe_ior - Float32(1.0)) / (safe_ior + Float32(1.0))
        var f0 = ratio * ratio
        self.asset.specular_factor = max(Float32(0.0), min(Float32(2.0), f0 / Float32(0.04)))
        self.asset.iridescence_ior = safe_ior
        if isfinite(wetness) and wetness > Float32(0.01):
            self.asset.flags |= MAT_FLAG_ROAD_WETNESS
            var w_cc = max(Float32(0.0), min(Float32(1.0), wetness))
            if w_cc > self.asset.clearcoat:
                self.asset.clearcoat = w_cc
                self.asset.clearcoat_roughness = Float32(0.06)
                self.asset.flags |= MAT_FLAG_CLEARCOAT
        if isfinite(sheen) and sheen > Float32(0.01):
            var s = max(Float32(0.0), min(Float32(1.0), sheen))
            self.asset.sheen_color = Vec3(s, s, s)
            self.asset.sheen_roughness = Float32(0.55)
            self.asset.flags |= MAT_FLAG_SHEEN
        if isfinite(subsurface) and subsurface > Float32(0.01):
            var sss = max(Float32(0.0), min(Float32(1.0), subsurface))
            self.asset.subsurface_amount = sss
            self.asset.subsurface_color = self.asset.base_color
            self.asset.flags |= MAT_FLAG_SUBSURFACE
        if isfinite(iridescence) and iridescence > Float32(0.01):
            self.asset.iridescence = max(Float32(0.0), min(Float32(1.0), iridescence))
            self.asset.iridescence_thickness_nm = (
                max(Float32(100.0), min(Float32(1200.0), iridescence_thickness_nm))
                if isfinite(iridescence_thickness_nm)
                else Float32(420.0)
            )
            self.asset.flags |= MAT_FLAG_IRIDESCENCE


def _hash_pending_spv(words: List[UInt32]) -> UInt64:
    if len(words) == 0:
        return UInt64(0)
    var hash: UInt64 = UInt64(14695981039346656037)
    comptime FNV_PRIME: UInt64 = UInt64(1099511628211)
    hash = (hash ^ UInt64(len(words))) * FNV_PRIME
    for i in range(len(words)):
        hash = (hash ^ UInt64(words[i])) * FNV_PRIME
    return hash if hash != 0 else UInt64(1)


def _hash_pending_pixels(pixels: List[UInt32], w: Int, h: Int) -> UInt64:
    if w <= 0 or h <= 0 or len(pixels) < w * h:
        return UInt64(0)
    var hash: UInt64 = UInt64(14695981039346656037)
    comptime FNV_PRIME: UInt64 = UInt64(1099511628211)
    hash = (hash ^ UInt64(w)) * FNV_PRIME
    hash = (hash ^ UInt64(h)) * FNV_PRIME
    var n = w * h
    for i in range(n):
        hash = (hash ^ UInt64(pixels[i])) * FNV_PRIME
    return hash if hash != 0 else UInt64(1)


def _hash_pending_f32s(vals: List[Float32], w: Int, h: Int) -> UInt64:
    if w <= 0 or h <= 0 or len(vals) < w * h:
        return UInt64(0)
    var hash: UInt64 = UInt64(14695981039346656037)
    comptime FNV_PRIME: UInt64 = UInt64(1099511628211)
    hash = (hash ^ UInt64(w)) * FNV_PRIME
    hash = (hash ^ UInt64(h)) * FNV_PRIME
    var n = w * h
    for i in range(n):
        var q = Int(max(Float32(-1000.0), min(Float32(1000.0), vals[i])) * Float32(65535.0))
        hash = (hash ^ UInt64(q)) * FNV_PRIME
    return hash if hash != 0 else UInt64(1)


def stage_material_signature(mat: StageMaterial) -> UInt64:
    var w = BlobWriter()
    w.integer(mat.kind)
    w.text(mat.shader_name)
    ref a = mat.asset
    w.vec3(a.base_color)
    w.f32(a.opacity)
    w.f32(a.roughness)
    w.f32(a.metallic)
    w.f32(a.specular_factor)
    w.f32(a.alpha_cutoff)
    w.vec3(a.emissive)
    w.f32(a.clearcoat)
    w.f32(a.clearcoat_roughness)
    w.f32(a.iridescence)
    w.f32(a.iridescence_thickness_nm)
    w.f32(a.iridescence_ior)
    w.vec3(a.sheen_color)
    w.f32(a.sheen_roughness)
    w.vec3(a.subsurface_color)
    w.f32(a.subsurface_amount)
    w.u32(a.domain)
    w.u32(a.flags)
    w.integer(Int(a.albedo_slot))
    w.integer(Int(a.normal_slot))
    w.integer(Int(a.orm_slot))
    w.integer(Int(a.emissive_slot))
    w.integer(Int(a.detail_normal_slot))
    w.integer(Int(a.subsurface_slot))
    w.integer(Int(a.vat_pos_slot))
    w.integer(Int(a.vat_nrm_slot))
    w.f32(a.detail_uv_scale)
    w.f32(a.detail_normal_strength)
    w.f32(a.uv_scale_x)
    w.f32(a.uv_scale_y)
    w.u64(_hash_pending_pixels(mat.pending_albedo_px, mat.pending_albedo_w, mat.pending_albedo_h))
    w.u64(_hash_pending_pixels(mat.pending_normal_px, mat.pending_normal_w, mat.pending_normal_h))
    w.u64(_hash_pending_pixels(mat.pending_orm_px, mat.pending_orm_w, mat.pending_orm_h))
    w.u64(_hash_pending_pixels(mat.pending_emissive_px, mat.pending_emissive_w, mat.pending_emissive_h))
    w.u64(_hash_pending_pixels(mat.pending_bent_normal_px, mat.pending_bent_normal_w, mat.pending_bent_normal_h))
    w.u64(_hash_pending_pixels(mat.pending_aux_px, mat.pending_aux_w, mat.pending_aux_h))
    w.u64(_hash_pending_f32s(mat.pending_heights, mat.pending_heights_w, mat.pending_heights_h))
    w.u64(_hash_pending_pixels(mat.pending_weather_mask_px, mat.pending_weather_mask_w, mat.pending_weather_mask_h))
    w.f32(mat.ior)
    w.text(mat.projection)
    w.u64(_hash_pending_spv(mat.pending_shader_spv))
    w.u64(_hash_pending_spv(mat.pending_shader_spv_rt))
    w.text(mat.pending_shader_glsl)
    w.text(mat.pending_shader_wgsl)
    w.integer(1 if mat.has_shader_params else 0)
    if mat.has_shader_params:
        for pi in range(len(mat.shader_params.values)):
            w.f32(mat.shader_params.values[pi])
    if mat.kind == STAGE_MAT_GLASS:
        w.f32(mat.glass_params.ior)
        w.vec3(mat.glass_params.tint)
        w.f32(mat.glass_params.opacity)
        w.f32(mat.glass_params.density)
        w.f32(mat.glass_params.roughness)
        w.f32(mat.glass_params.dispersion)
    elif mat.kind == STAGE_MAT_CEL:
        w.vec3(mat.cel_params.sss_shadow_tint)
        w.integer(mat.cel_params.sss_tex)
        w.integer(mat.cel_params.ilm_tex)
        w.f32(mat.cel_params.shadow_threshold)
        w.f32(mat.cel_params.shadow_feather)
        w.vec3(mat.cel_params.rim_color)
        w.f32(mat.cel_params.rim_power)
        w.f32(mat.cel_params.rim_threshold)
        w.f32(mat.cel_params.spec_intensity)
        w.f32(mat.cel_params.spec_step_threshold)
        w.f32(mat.cel_params.hair_halo_strength)
        w.f32(mat.cel_params.hair_shift)
        w.f32(mat.cel_params.outline_width_px)
        w.vec3(mat.cel_params.outline_color)
        w.f32(mat.cel_params.outline_z_bias)
        w.f32(mat.cel_params.outline_fov_dist_cap)
        w.f32(mat.cel_params.inner_ink_strength)
        w.f32(mat.cel_params.ambient_floor)
        w.integer(1 if mat.cel_params.use_vertex_color_channels else 0)
        w.integer(1 if mat.cel_params.receive_scene_shadows else 0)
        w.integer(1 if mat.cel_params.use_custom_light_dir else 0)
        w.vec3(mat.cel_params.custom_light_dir)
        w.f32(mat.cel_params.custom_light_intensity)
    var h = fnv64(w.data)
    return h if h != 0 else UInt64(1)
