"""Bake sketch geometry, material maps, lookdev metadata, tweaks, and feature-downgrade manifest into a portable WebGPU/WebGL2 Scene v7 take."""
from std.collections import Dict
from std.math import abs, isfinite, max, min, round
from flint.assets.bc_compress import decode_bc6h_hdr, f32_to_uf16_bits
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.render.aaa_ibl import BakedIblEnvironment
from flint.ecs.world import Entity
from flint.platform.os import write_bytes
from flint.render.material_graph import BINDLESS_SLOT_NONE, MAT_FLAG_ALPHA_BLEND, MAT_UV1_SHIFT, MaterialAsset
from flint.render.render_world import RenderWorld, ScalableRenderer
from flint.render.shader_dsl import SHADER_PARAM_MAX_FLOATS
from flint.render.surface_shader import SurfaceShader
from flint.render.texture_bake import TextureBake
from flint.sketch.host import SketchHostContext
from flint.sketch.stage import Stage3D, StageStateResource, _mesh_signature

comptime SCENE_V7_VERSION: UInt32 = 7
comptime MESH_FLAG_OCT_NORMALS: UInt32 = 1 << 0
comptime MESH_FLAG_F16_UVS: UInt32 = 1 << 1
comptime MESH_FLAG_U16_INDICES: UInt32 = 1 << 2

comptime DOWNGRADE_IRIDESCENCE: UInt32 = 1 << 0
comptime DOWNGRADE_SUBSURFACE: UInt32 = 1 << 1
comptime DOWNGRADE_CUSTOM_SHADER: UInt32 = 1 << 2
comptime DOWNGRADE_DETAIL_NORMAL: UInt32 = 1 << 3
comptime DOWNGRADE_GLASS: UInt32 = 1 << 4
comptime DOWNGRADE_TOON: UInt32 = 1 << 5
comptime DOWNGRADE_WATER: UInt32 = 1 << 6
comptime DOWNGRADE_PARTICLES: UInt32 = 1 << 7
comptime DOWNGRADE_FOG: UInt32 = 1 << 8
comptime DOWNGRADE_BLOOM: UInt32 = 1 << 9
comptime DOWNGRADE_CAMERA_TEXTURE: UInt32 = 1 << 10


def _put_u16(mut w: BlobWriter, v: UInt16):
    w.u8(UInt8(v & UInt16(0xFF)))
    w.u8(UInt8((v >> 8) & UInt16(0xFF)))


def _put_i16(mut w: BlobWriter, v: Int16):
    _put_u16(w, UInt16(v))


def _f32_to_f16_u16(v: Float32) -> UInt16:
    """Encodes a signed Float32 into IEEE-754 binary16 (`UInt16`) preserving negative UVs."""
    var sign = UInt16(0x8000) if v < Float32(0.0) else UInt16(0)
    var mag = UInt16(f32_to_uf16_bits(abs(v)) & 0x7FFF)
    return sign | mag


def _encode_oct_normal_i16(nx: Float32, ny: Float32, nz: Float32) -> Tuple[Int16, Int16]:
    """Encodes a unit 3D normal into 2x Int16 octahedral coordinates matching `sketch_hosted.py`."""
    var inv_l1 = abs(nx) + abs(ny) + abs(nz)
    if inv_l1 < Float32(1e-8) or not isfinite(inv_l1):
        return (Int16(0), Int16(0))
    var ox = nx / inv_l1
    var oy = ny / inv_l1
    if nz < Float32(0.0):
        var sx = Float32(1.0) if ox >= Float32(0.0) else Float32(-1.0)
        var sy = Float32(1.0) if oy >= Float32(0.0) else Float32(-1.0)
        var next_ox = (Float32(1.0) - abs(oy)) * sx
        var next_oy = (Float32(1.0) - abs(ox)) * sy
        ox = next_ox
        oy = next_oy
    var qx = Int(round(ox * Float32(32767.0)))
    var qy = Int(round(oy * Float32(32767.0)))
    if qx < -32767:
        qx = -32767
    elif qx > 32767:
        qx = 32767
    if qy < -32767:
        qy = -32767
    elif qy > 32767:
        qy = 32767
    return (Int16(qx), Int16(qy))


def _json_f32(v: Float32, fallback: Float32 = 0.0) -> String:
    return String(Float64(v if isfinite(v) else fallback))


def _json_vec3(v: Vec3, fallback: Vec3 = Vec3()) -> String:
    return (
        "["
        + _json_f32(v.x, fallback.x)
        + ", "
        + _json_f32(v.y, fallback.y)
        + ", "
        + _json_f32(v.z, fallback.z)
        + "]"
    )


struct _TextureTable(Movable):
    var data: BlobWriter
    var ids: Dict[UInt64, Int]

    def __init__(out self):
        self.data = BlobWriter()
        self.ids = Dict[UInt64, Int]()

    def image(mut self, source: TextureBake, slot: UInt16) -> UInt32:
        if slot == BINDLESS_SLOT_NONE:
            return 0
        var index = Int(slot)
        if index < 0 or index >= len(source.images):
            return 0  # zero selects the viewer's default surface
        var key = (UInt64(source.revisions[index]) << 32) | UInt64(index)
        var known = self.ids.get(key)
        if known:
            return UInt32(known.value())
        var id = len(self.ids) + 1
        self.ids[key] = id
        ref texture = source.images[index]
        self.data.u32(UInt32(texture.width))
        self.data.u32(UInt32(texture.height))
        for y in range(texture.height):
            for x in range(texture.width):
                var c = texture.pixels[y * texture.width + x]
                self.data.u8(UInt8(c >> 16))
                self.data.u8(UInt8(c >> 8))
                self.data.u8(UInt8(c))
                self.data.u8(UInt8(c >> 24))
        return UInt32(id)

    def material(mut self, mut draw: BlobWriter, mat: MaterialAsset, source: TextureBake):
        draw.vec3(mat.base_color)
        draw.vec3(mat.emissive)
        draw.f32(mat.roughness)
        draw.f32(mat.metallic)
        draw.f32(mat.opacity)
        draw.f32(mat.alpha_cutoff)
        draw.f32(mat.uv_scale_x)
        draw.f32(mat.uv_scale_y)
        draw.f32(mat.clearcoat)
        draw.f32(mat.clearcoat_roughness)
        draw.u32(UInt32((mat.flags & MAT_FLAG_ALPHA_BLEND) != 0 or mat.opacity < 1 and mat.alpha_cutoff == 0))
        draw.u32(self.image(source, mat.albedo_slot))
        draw.u32(self.image(source, mat.normal_slot))
        draw.u32(self.image(source, mat.orm_slot))
        draw.u32(self.image(source, mat.emissive_slot))
        draw.u32((mat.flags >> MAT_UV1_SHIFT) & 31)
        draw.f32(mat.specular_factor)
        draw.vec3(mat.sheen_color)
        draw.f32(mat.sheen_roughness)
        draw.u32(UInt32(Int32(mat.custom_shader_id)))


struct _ScenePaths(Movable):
    """Intern named ancestry across frames. Unnamed transform nodes are transparent."""

    var names: Dict[String, Int]
    var nodes: Dict[UInt64, Int]
    var strings: BlobWriter
    var paths: BlobWriter

    def __init__(out self):
        self.names = Dict[String, Int]()
        self.nodes = Dict[UInt64, Int]()
        self.strings = BlobWriter()
        self.paths = BlobWriter()

    def path(mut self, stage: Stage3D, handle: Int, mut cache: Dict[Int, Int]) -> Int:
        if handle < 0:
            return 0
        var known = cache.get(handle, -1)
        if known >= 0:
            return known
        var parent = self.path(stage, stage.parent_of(handle), cache)
        var name = stage.name_of(handle)
        if name:
            var label = self.names.get(name, -1)
            if label < 0:
                label = len(self.names)
                self.names[name] = label
                self.strings.text(name)
            var key = (UInt64(parent) << 32) | UInt64(label)
            var node = self.nodes.get(key, 0)
            if node == 0:
                node = len(self.nodes) + 1
                self.nodes[key] = node
                self.paths.u32(UInt32(parent))
                self.paths.u32(UInt32(label))
            parent = node
        cache[handle] = parent
        return parent


def _report_material_fallbacks(
    mat: MaterialAsset,
    material: Int,
    renderer: ScalableRenderer,
    mut reported: UInt32,
):
    # Track every native feature layer once per export, including in animated takes.
    var features = UInt32(0)
    if mat.iridescence > 0:
        features |= DOWNGRADE_IRIDESCENCE
    if mat.subsurface_amount > 0:
        features |= DOWNGRADE_SUBSURFACE
    if mat.custom_shader_id >= 0:
        features |= DOWNGRADE_CUSTOM_SHADER
    if mat.detail_normal_strength > 0:
        features |= DOWNGRADE_DETAIL_NORMAL
    if renderer.cpu_material_glass.get(material):
        features |= DOWNGRADE_GLASS
    elif (mat.flags & MAT_FLAG_ALPHA_BLEND) != 0 and mat.opacity < Float32(0.99) and mat.alpha_cutoff == 0:
        features |= DOWNGRADE_GLASS
    if renderer.cpu_material_cel.get(material):
        features |= DOWNGRADE_TOON
    if mat.emissive.length_squared() > Float32(2.0):
        features |= DOWNGRADE_BLOOM

    var native_only_mask = (
        DOWNGRADE_IRIDESCENCE
        | DOWNGRADE_SUBSURFACE
        | DOWNGRADE_CUSTOM_SHADER
        | DOWNGRADE_DETAIL_NORMAL
    )
    var fresh_native = (features & native_only_mask) & ~reported
    reported |= features
    if fresh_native == 0:
        return
    var labels = String()
    if (fresh_native & DOWNGRADE_IRIDESCENCE) != 0:
        labels += " iridescence"
    if (fresh_native & DOWNGRADE_SUBSURFACE) != 0:
        labels += " subsurface"
    if (fresh_native & DOWNGRADE_CUSTOM_SHADER) != 0:
        labels += " custom-shader"
    if (fresh_native & DOWNGRADE_DETAIL_NORMAL) != 0:
        labels += " detail-normal"
    print(
        "[Flint Sketch Web] Material",
        material,
        "uses native layers:",
        labels,
        "— capturing the base PBR material.",
    )


def _append_downgrade(mut out: String, mut count: Int, feature: String, tier: String, reason: String):
    if count > 0:
        out += ", "
    out += (
        '{"feature": '
        + json_quote(feature)
        + ', "tier": '
        + json_quote(tier)
        + ', "reason": '
        + json_quote(reason)
        + "}"
    )
    count += 1


@fieldwise_init
struct CustomShaderWebEntry(Copyable, Movable):
    """Transpiled GLSL ES 3.00 + WGSL custom surface shader payload for `.meta.json`."""
    var id: Int
    var name: String
    var glsl_es300: String
    var wgsl: String
    var params: List[Float32]


def build_custom_shader_web_entry(shader_id: Int, shader: SurfaceShader) -> CustomShaderWebEntry:
    """Compiles a `SurfaceShader` directly to GLSL ES 3.00 + WGSL matching `sketch_web.html` v2 ABI."""
    var glsl = shader.compile_glsl_es300(include_version_header=False)
    var wgsl = shader.compile_wgsl()
    var block = shader.extract_params()
    var params = List[Float32](capacity=SHADER_PARAM_MAX_FLOATS)
    for i in range(SHADER_PARAM_MAX_FLOATS):
        params.append(block.values[i])
    return CustomShaderWebEntry(shader_id, shader.name, glsl^, wgsl^, params^)


def _serialize_custom_shaders_json(entries: List[CustomShaderWebEntry]) -> String:
    var out = String("[")
    for i in range(len(entries)):
        if i > 0:
            out += ", "
        ref e = entries[i]
        out += '{"id": ' + String(e.id)
        out += ', "name": ' + json_quote(e.name)
        out += ', "glsl_es300": ' + json_quote(e.glsl_es300)
        out += ', "wgsl": ' + json_quote(e.wgsl)
        out += ', "params": ['
        for p in range(len(e.params)):
            if p > 0:
                out += ", "
            out += _json_f32(e.params[p], Float32(0.0))
        out += "]}"
    out += "]"
    return out^


def _build_meta_json(
    stage: Stage3D,
    world: RenderWorld,
    renderer: ScalableRenderer,
    st: StageStateResource,
    downgrade_mask: UInt32,
    extra_custom_shaders: List[CustomShaderWebEntry] = List[CustomShaderWebEntry](),
    draw_detail_maps: List[UInt32] = List[UInt32](),
) -> String:
    var mask = downgrade_mask
    var custom_shaders = extra_custom_shaders.copy()
    var missing_web_shader = False
    if len(custom_shaders) == 0 and len(renderer.cpu_surface_shaders) > 0:
        for sh_idx in range(len(renderer.cpu_surface_shaders)):
            var sh_name = renderer.cpu_surface_shaders[sh_idx][0]
            if sh_name.byte_length() == 0:
                sh_name = "surface_" + String(sh_idx)
            var web_src = renderer.get_surface_shader_web_sources(sh_idx)
            var glsl_src = web_src[0]
            var wgsl_src = web_src[1]
            if glsl_src.byte_length() == 0 and wgsl_src.byte_length() == 0:
                # Raw SPIR-V shader without authentic SurfaceShader GLSL/WGSL: accurately keep DOWNGRADE_CUSTOM_SHADER.
                missing_web_shader = True
                continue
            var params = List[Float32](capacity=SHADER_PARAM_MAX_FLOATS)
            if sh_idx < len(renderer.cpu_surface_shader_params):
                ref pb = renderer.cpu_surface_shader_params[sh_idx]
                for p in range(SHADER_PARAM_MAX_FLOATS):
                    params.append(pb.values[p])
            else:
                for _ in range(SHADER_PARAM_MAX_FLOATS):
                    params.append(Float32(0.0))
            custom_shaders.append(CustomShaderWebEntry(sh_idx, sh_name^, glsl_src^, wgsl_src^, params^))
    var has_native_custom_glsl = False
    var has_native_custom_wgsl = False
    var first_glsl = String()
    var first_wgsl = String()
    for i in range(len(custom_shaders)):
        if custom_shaders[i].glsl_es300.byte_length() > 0:
            if not has_native_custom_glsl:
                first_glsl = custom_shaders[i].glsl_es300
            has_native_custom_glsl = True
        if custom_shaders[i].wgsl.byte_length() > 0:
            if not has_native_custom_wgsl:
                first_wgsl = custom_shaders[i].wgsl
            has_native_custom_wgsl = True
    if (has_native_custom_glsl or has_native_custom_wgsl) and not missing_web_shader:
        mask &= ~DOWNGRADE_CUSTOM_SHADER
    if renderer.water_enabled:
        mask |= DOWNGRADE_WATER
    if len(st.particles) > 0 or len(world.particle_emitters) > 0:
        mask |= DOWNGRADE_PARTICLES

    var fog_enabled = st.active_mood == "neon_rain" or st.active_mood == "moonlit_fog"
    var fog_density = Float32(0.012) if fog_enabled else Float32(0.0)
    var fog_color = Vec3(0.14, 0.19, 0.28) if st.active_mood == "moonlit_fog" else Vec3(0.10, 0.08, 0.18)
    var bloom_intensity = Float32(0.18) if (mask & DOWNGRADE_BLOOM) != 0 else Float32(0.0)
    var bloom_threshold = Float32(1.0)
    if renderer.bloom_explicitly_set:
        bloom_intensity = renderer.bloom_intensity
        bloom_threshold = renderer.bloom_threshold
        if bloom_intensity > Float32(0.001):
            mask |= DOWNGRADE_BLOOM
        else:
            mask &= ~DOWNGRADE_BLOOM
    elif renderer.bloom_intensity > Float32(0.001):
        bloom_intensity = renderer.bloom_intensity
        bloom_threshold = renderer.bloom_threshold
        mask |= DOWNGRADE_BLOOM
    if renderer.uses_vulkan():
        ref gpu = renderer.gpu_slot[0]
        if gpu.enable_froxel_fog:
            fog_enabled = True
            fog_density = gpu.fog_density
            fog_color = gpu.fog_albedo
        if (not renderer.bloom_explicitly_set) and gpu.bloom_intensity > Float32(0.001):
            bloom_intensity = gpu.bloom_intensity
            bloom_threshold = gpu.bloom_threshold
            mask |= DOWNGRADE_BLOOM
        if len(gpu.camera_feeds) > 0:
            mask |= DOWNGRADE_CAMERA_TEXTURE
    if fog_enabled:
        mask |= DOWNGRADE_FOG

    var toon_enabled = (mask & DOWNGRADE_TOON) != 0
    var toon_bands = Float32(3.0)
    var toon_rim = Float32(0.35)
    for item in renderer.cpu_material_cel.items():
        var rim_mag = item.value.rim_color.length()
        if rim_mag > Float32(0.0):
            toon_rim = min(Float32(1.0), max(toon_rim, rim_mag))
        break

    var glass_enabled = (mask & DOWNGRADE_GLASS) != 0
    var glass_ior = Float32(1.5)
    for item in renderer.cpu_material_glass.items():
        glass_ior = item.value.ior
        break

    var downgrades = String("[")
    var dcount = 0
    if (mask & DOWNGRADE_IRIDESCENCE) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "iridescence",
            "fallback",
            "Thin-film iridescence downgraded to base PBR specular",
        )
    if (mask & DOWNGRADE_SUBSURFACE) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "subsurface",
            "fallback",
            "Subsurface scattering downgraded to diffuse PBR",
        )
    if (mask & DOWNGRADE_CUSTOM_SHADER) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "custom-shader",
            "fallback",
            "Custom SPIR-V surface shader downgraded to base PBR",
        )
    if (mask & DOWNGRADE_DETAIL_NORMAL) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "detail-normal",
            "fallback",
            "Detail normal map layer omitted on WebGL2",
        )
    if (mask & DOWNGRADE_GLASS) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "glass",
            "approximated",
            "Thin-glass Fresnel and specular transmission approximated in WebGL2",
        )
    if (mask & DOWNGRADE_TOON) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "toon",
            "approximated",
            "Cel/toon band quantization approximated in WebGL2 lookdev shader",
        )
    if (mask & DOWNGRADE_PARTICLES) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "particles",
            "omitted",
            "GPU particle emitters are not baked into static WebGL2 takes",
        )
    if (mask & DOWNGRADE_FOG) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "fog",
            "approximated",
            "Volumetric froxel fog approximated with exponential aerial perspective",
        )
    if (mask & DOWNGRADE_CAMERA_TEXTURE) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "camera-texture",
            "omitted",
            "Live secondary camera-texture feeds are Vulkan-only",
        )
    downgrades += "]"

    var view = stage.camera_view()
    var tweaks_json = stage.export_web_tweaks_json()
    var out = String("{")
    out += '"version": 1'
    out += ', "handedness": "right"'
    out += ', "camera_basis": {'
    out += '"right": "world_up_cross_forward"'
    out += ', "handedness": -1'
    out += ', "up": [0, 1, 0]'
    out += ', "eye": ' + _json_vec3(view.eye)
    out += ', "target": ' + _json_vec3(view.target)
    out += ', "fov_deg": ' + _json_f32(view.fov_deg, Float32(55.0))
    out += ', "ortho_height": ' + _json_f32(view.ortho_height, Float32(0.0))
    out += "}"
    out += ', "mood": ' + json_quote(st.active_mood)
    out += ', "lookdev": {'
    out += '"toon": {"enabled": ' + ("true" if toon_enabled else "false")
    out += ', "bands": ' + _json_f32(toon_bands, Float32(3.0))
    out += ', "rim_strength": ' + _json_f32(toon_rim, Float32(0.35)) + "}"
    out += ', "glass": {"enabled": ' + ("true" if glass_enabled else "false")
    out += ', "ior": ' + _json_f32(glass_ior, Float32(1.5)) + "}"
    out += ', "water": {"enabled": ' + ("true" if renderer.water_enabled else "false")
    out += ', "level_y": ' + _json_f32(renderer.water_level_y, Float32(0.0))
    out += ', "absorption": ' + _json_vec3(renderer.water_absorption_rgb, Vec3(0.32, 0.075, 0.035))
    out += ', "wave_scale": ' + _json_f32(renderer.water_wave_scale, Float32(1.0))
    out += ', "foam": ' + _json_f32(renderer.water_foam, Float32(0.25))
    out += ', "min_xz": [' + _json_f32(renderer.water_bounds_min_xz[0], Float32(-20.0)) + ", " + _json_f32(renderer.water_bounds_min_xz[1], Float32(-20.0)) + "]"
    out += ', "max_xz": [' + _json_f32(renderer.water_bounds_max_xz[0], Float32(20.0)) + ", " + _json_f32(renderer.water_bounds_max_xz[1], Float32(20.0)) + "]}"
    out += ', "bloom": {"enabled": ' + ("true" if bloom_intensity > Float32(0.0) else "false")
    out += ', "intensity": ' + _json_f32(bloom_intensity, Float32(0.0))
    out += ', "threshold": ' + _json_f32(bloom_threshold, Float32(1.0)) + "}"
    out += ', "fog": {"enabled": ' + ("true" if fog_enabled else "false")
    out += ', "color": ' + _json_vec3(fog_color, Vec3(0.14, 0.19, 0.28))
    out += ', "density": ' + _json_f32(fog_density, Float32(0.0)) + "}"
    out += "}"
    out += ', "supported_catalog": ["iridescence", "subsurface", "custom-shader", "detail-normal", "glass", "toon", "water", "particles", "fog", "bloom", "camera-texture"]'
    out += ', "scene_version": 7'
    out += ', "downgrades": ' + downgrades
    if has_native_custom_glsl:
        out += ', "custom_shader_native_webgl2": true'
        out += ', "custom_shader_glsl": ' + json_quote(first_glsl)
    else:
        out += ', "custom_shader_native_webgl2": false'
    if has_native_custom_wgsl:
        out += ', "custom_shader_native_webgpu": true'
        out += ', "custom_shader_wgsl": ' + json_quote(first_wgsl)
    else:
        out += ', "custom_shader_native_webgpu": false'
    if len(custom_shaders) > 0:
        out += ', "custom_shaders": ' + _serialize_custom_shaders_json(custom_shaders)
    else:
        out += ', "custom_shaders": []'
    out += ', "image_effects": ['
    var fx_written = 0
    for fx_i in range(len(renderer.cpu_image_effects)):
        ref fx = renderer.cpu_image_effects[fx_i]
        if fx.wgsl.byte_length() == 0 and fx.glsl_es300.byte_length() == 0:
            continue
        if fx_written > 0:
            out += ", "
        out += '{"id": ' + String(fx_i)
        out += ', "order": ' + String(fx_written)
        out += ', "name": ' + json_quote(fx.name)
        out += ', "enabled": ' + ("true" if fx.enabled else "false")
        out += ', "wgsl": ' + json_quote(fx.wgsl)
        out += ', "glsl_es300": ' + json_quote(fx.glsl_es300)
        out += ', "params": ['
        for fp in range(SHADER_PARAM_MAX_FLOATS):
            if fp > 0:
                out += ", "
            var pval = fx.params.values[fp] if fp < len(fx.params.values) else Float32(0.0)
            out += _json_f32(pval, Float32(0.0))
        out += "]}"
        fx_written += 1
    out += "]"
    if st.camera_spline_active and len(st.camera_spline_path.keyframes) > 0:
        out += ', "camera_spline": {'
        out += '"name": ' + json_quote(st.camera_spline_path.name)
        out += ', "duration_s": ' + _json_f32(st.camera_spline_duration_s, Float32(10.0))
        out += ', "loop": ' + ("true" if st.camera_spline_loop else "false")
        out += ', "keyframes": ['
        for ki in range(len(st.camera_spline_path.keyframes)):
            if ki > 0:
                out += ", "
            ref kf = st.camera_spline_path.keyframes[ki]
            out += '{"t": ' + _json_f32(kf.time_sec, Float32(0.0))
            out += ', "pos": ' + _json_vec3(kf.pos)
            out += ', "look_at": ' + _json_vec3(kf.look_at)
            out += ', "roll_deg": ' + _json_f32(kf.roll_deg, Float32(0.0))
            out += ', "fov_deg": ' + _json_f32(kf.fov_deg, Float32(55.0)) + "}"
        out += "]}"
    else:
        out += ', "camera_spline": null'
    out += ', "gaussian_splats": ['
    var gs_written = 0
    var gs_total_count = 0
    for gi in range(len(world.splat_clouds_3d)):
        ref pkt = world.splat_clouds_3d[gi]
        if pkt.cloud_id < 0 or pkt.cloud_id >= len(renderer.cpu_3dgs_clouds):
            continue
        ref cloud = renderer.cpu_3dgs_clouds[pkt.cloud_id]
        if not cloud.live or len(cloud.splats) == 0:
            continue
        if gs_written > 0:
            out += ", "
        var eff_deg = min(pkt.max_sh_degree, cloud.max_sh_degree)
        out += '{"id": ' + String(gs_written)
        out += ', "cloud_id": ' + String(pkt.cloud_id)
        out += ', "name": ' + json_quote(cloud.name)
        out += ', "count": ' + String(len(cloud.splats))
        out += ', "sh_degree": ' + String(eff_deg)
        out += ', "bounds_min": ' + _json_vec3(cloud.bounds_min)
        out += ', "bounds_max": ' + _json_vec3(cloud.bounds_max)
        out += ', "transform": ['
        for ti in range(16):
            if ti > 0:
                out += ", "
            out += _json_f32(pkt.world_mat.values[ti], Float32(0.0))
        out += "]}"
        gs_written += 1
        gs_total_count += len(cloud.splats)
    out += "]"
    out += ', "gaussian_splats_count": ' + String(gs_total_count)
    out += ', "draw_detail_maps": ['
    for di in range(len(draw_detail_maps)):
        if di > 0:
            out += ", "
        out += String(draw_detail_maps[di])
    out += "]"
    out += ', "tweaks": ' + tweaks_json
    out += "}"
    return out^


def _write_environment(mut writer: BlobWriter, probe: BakedIblEnvironment):
    # Decode exactly the filtered BC6H texels uploaded to Vulkan. RGB16F cube
    # sampling and explicit mip selection are available in core WebGL 2.
    writer.u32(UInt32(probe.base_dim))
    writer.u32(UInt32(probe.mip_levels))
    for coeff in probe.sh9:
        writer.vec3(coeff)
    for mip in range(probe.mip_levels):
        var size = max(4, probe.base_dim >> mip)
        for face in range(6):
            var pixels = decode_bc6h_hdr(probe.mip_face_bytes[mip * 6 + face], size, size)
            for rgb in pixels:
                writer.u32(UInt32(f32_to_uf16_bits(rgb.x)) | (UInt32(f32_to_uf16_bits(rgb.y)) << 16))
                writer.u32(UInt32(f32_to_uf16_bits(rgb.z)) | UInt32(0x3C000000))


def bake_web_scene(mut host: SketchHostContext, path: String, count: Int, fps: Int, allow_empty: Bool = False) -> Bool:
    var hierarchy = _ScenePaths()
    var geometries = BlobWriter()
    var frames = BlobWriter()
    var textures = _TextureTable()
    var mesh_ids = Dict[UInt64, Int]()
    var probes = BlobWriter()
    var probe_count = 0
    var previous_revision = 0
    var reported_fallbacks = UInt32(0)
    var draw_detail_maps = List[UInt32]()
    var view = host.stage.camera_view()
    var dt = 1 / Float32(fps)
    for frame in range(count):
        host._guest_step_status = 0
        if not host.step_one_frame(0 if frame == 0 else dt) or host._guest_step_status != 0:
            return False
        if frame == 0:
            view = host.stage.camera_view()
        ref world = host.stage.app.resources.get_ptr[RenderWorld]().value()[]
        ref renderer = host.stage.app.resources.get_ptr[ScalableRenderer]().value()[]
        frames.vec3(world.sun_dir)
        frames.vec3(world.sun_radiance)
        frames.f32(world.ibl_intensity)
        frames.f32(world.camera.exposure)
        var sky_top = renderer.sky_top_rgb
        var sky_bottom = renderer.sky_bottom_rgb
        if renderer.solid_background.x >= 0:
            sky_top = ScalableRenderer._linear_to_argb_sky(renderer.solid_background)
            sky_bottom = sky_top
        frames.u32(sky_top)
        frames.u32(sky_bottom)
        ref st = host.stage.app.resources.get_ptr[StageStateResource]().value()[]
        if st.probe_revision != previous_revision:
            _write_environment(probes, st.environment_probe)
            previous_revision = st.probe_revision
            probe_count += 1
        frames.u32(UInt32(probe_count))
        frames.u32(UInt32(len(world.cluster_lights)))
        for light in world.cluster_lights:
            frames.vec3(light.position)
            frames.f32(light.radius)
            frames.vec3(light.radiance)
            frames.f32(Float32(light.kind))
            frames.vec3(light.axis_u)
            frames.f32(light.param0)
            frames.vec3(light.axis_v)
            frames.f32(light.param1)
        var draw = BlobWriter()
        var objects = 0
        var frame_ids = Dict[Int, Int]()
        var ancestry = Dict[Int, Int]()
        for mr in world.instances:
            if mr.mesh_id < 0 or mr.mesh_id >= len(renderer.cpu_meshes):
                continue
            var id = frame_ids.get(mr.mesh_id, -1)
            if id < 0:
                ref mesh = renderer.cpu_meshes[mr.mesh_id]
                var key = _mesh_signature(mesh)
                id = mesh_ids.get(key, -1)
                if id < 0:
                    id = len(mesh_ids)
                    mesh_ids[key] = id
                    var vcount = mesh.vertex_count()
                    var icount = len(mesh.indices)
                    var mesh_flags = UInt32(0)
                    if len(mesh.normals) == vcount * 3 and vcount > 0:
                        mesh_flags |= MESH_FLAG_OCT_NORMALS
                    if len(mesh.texcoords) == vcount * 2 and vcount > 0:
                        mesh_flags |= MESH_FLAG_F16_UVS
                    if icount > 0 and vcount <= 65535:
                        mesh_flags |= MESH_FLAG_U16_INDICES
                    geometries.u32(mesh_flags)
                    geometries.u32(UInt32(len(mesh.positions)))
                    for v in mesh.positions:
                        geometries.f32(v)
                    if (mesh_flags & MESH_FLAG_OCT_NORMALS) != 0:
                        geometries.u32(UInt32(vcount * 2))
                        for vi in range(vcount):
                            var qn = _encode_oct_normal_i16(
                                mesh.normals[vi * 3 + 0],
                                mesh.normals[vi * 3 + 1],
                                mesh.normals[vi * 3 + 2],
                            )
                            _put_i16(geometries, qn[0])
                            _put_i16(geometries, qn[1])
                    else:
                        geometries.u32(UInt32(len(mesh.normals)))
                        for n in mesh.normals:
                            geometries.f32(n)
                    if (mesh_flags & MESH_FLAG_F16_UVS) != 0:
                        geometries.u32(UInt32(vcount * 2))
                        for uv in mesh.texcoords:
                            _put_u16(geometries, _f32_to_f16_u16(uv))
                    else:
                        geometries.u32(UInt32(len(mesh.texcoords)))
                        for uv in mesh.texcoords:
                            geometries.f32(uv)
                    var vertex_colors = vcount * 4
                    if len(mesh.colors) == vertex_colors:
                        geometries.u32(UInt32(vertex_colors))
                        geometries.data.extend(mesh.colors.copy())
                    else:
                        geometries.u32(0)
                    geometries.u32(UInt32(icount))
                    if (mesh_flags & MESH_FLAG_U16_INDICES) != 0:
                        for index in mesh.indices:
                            _put_u16(geometries, UInt16(index & 0xFFFF))
                        if (icount & 1) == 1:
                            # 4-byte align following fields so browser Float32Array views never throw RangeError.
                            _put_u16(geometries, UInt16(0))
                    else:
                        for index in mesh.indices:
                            geometries.u32(UInt32(index))
                    if len(mesh.texcoords1) == vcount * 2 and vcount > 0:
                        geometries.u32(UInt32(len(mesh.texcoords1)))
                        if (mesh_flags & MESH_FLAG_F16_UVS) != 0:
                            for uv in mesh.texcoords1:
                                _put_u16(geometries, _f32_to_f16_u16(uv))
                        else:
                            for uv in mesh.texcoords1:
                                geometries.f32(uv)
                    else:
                        geometries.u32(0)
                frame_ids[mr.mesh_id] = id
            var handle = host.stage.handle_for(Entity.from_bits(mr.entity_id))
            var path_id = hierarchy.path(host.stage, handle, ancestry)
            for i in range(max(1, mr.batch_count)):
                draw.u32(UInt32(handle))
                draw.u32(UInt32(path_id))
                draw.u32(UInt32(id))
                draw.u32(UInt32(mr.cast_shadows))
                var matrix = mr.world_mat.copy()
                var material = mr.material_id
                if mr.batch_count:
                    ref member = world.batch_members[mr.batch_start + i]
                    matrix = member.world_mat.copy()
                    material = member.material_override
                comptime for j in range(16):
                    draw.f32(matrix.values[j])
                if material < 0:
                    material = renderer.cpu_mesh_materials[mr.mesh_id]
                var detail_tex_id = UInt32(0)
                if material >= 0 and material < len(renderer.materials):
                    ref mat_ref = renderer.materials[material]
                    _report_material_fallbacks(mat_ref, material, renderer, reported_fallbacks)
                    textures.material(draw, mat_ref, renderer.texture_bake)
                    if mat_ref.detail_normal_slot != BINDLESS_SLOT_NONE:
                        detail_tex_id = textures.image(renderer.texture_bake, mat_ref.detail_normal_slot)
                else:
                    textures.material(draw, MaterialAsset(), renderer.texture_bake)
                draw_detail_maps.append(detail_tex_id)
                objects += 1
        frames.u32(UInt32(objects))
        frames.data.extend(draw.data.copy())
    ref final_world = host.stage.app.resources.get_ptr[RenderWorld]().value()[]
    ref final_renderer = host.stage.app.resources.get_ptr[ScalableRenderer]().value()[]
    var total_splat_count = 0
    var active_splat_pkts = List[Int]()
    for gi in range(len(final_world.splat_clouds_3d)):
        ref pkt = final_world.splat_clouds_3d[gi]
        if pkt.cloud_id >= 0 and pkt.cloud_id < len(final_renderer.cpu_3dgs_clouds):
            ref cloud = final_renderer.cpu_3dgs_clouds[pkt.cloud_id]
            if cloud.live and len(cloud.splats) > 0:
                active_splat_pkts.append(gi)
                total_splat_count += len(cloud.splats)

    if len(mesh_ids) == 0 and total_splat_count == 0 and not allow_empty:
        print("[Flint Sketch Host] No visible triangle meshes or 3DGS splats for the browser preview.")
        return False
    var out = BlobWriter()
    out.u32(SCENE_V7_VERSION)
    out.u32(UInt32(fps))
    out.u32(UInt32(count))
    out.vec3(view.eye)
    out.vec3(view.target)
    out.f32(view.fov_deg)
    out.f32(view.ortho_height)
    out.u32(UInt32(len(mesh_ids)))
    out.data.extend(geometries.data.copy())
    out.u32(UInt32(len(textures.ids)))
    out.data.extend(textures.data.data.copy())
    out.u32(UInt32(probe_count))
    out.data.extend(probes.data.copy())
    out.data.extend(frames.data.copy())
    out.u32(UInt32(len(hierarchy.names)))
    out.data.extend(hierarchy.strings.data.copy())
    out.u32(UInt32(len(hierarchy.nodes)))
    out.data.extend(hierarchy.paths.data.copy())
    if total_splat_count > 0:
        out.u32(UInt32(0x53474433))  # "3DGS" LE trailing chunk
        out.u32(UInt32(1))           # chunk_version = 1
        out.u32(UInt32(len(active_splat_pkts)))
        for ai in range(len(active_splat_pkts)):
            ref pkt = final_world.splat_clouds_3d[active_splat_pkts[ai]]
            ref cloud = final_renderer.cpu_3dgs_clouds[pkt.cloud_id]
            var eff_deg = max(0, min(3, min(pkt.max_sh_degree, cloud.max_sh_degree)))
            var k_rest = 3 * ((eff_deg + 1) * (eff_deg + 1) - 1)
            out.u32(UInt32(len(cloud.splats)))
            out.u32(UInt32(eff_deg))
            out.u32(UInt32(0))
            for mi in range(16):
                out.f32(pkt.world_mat.values[mi])
            for si in range(len(cloud.splats)):
                ref sp = cloud.splats[si]
                var q = sp.rot.normalized()
                out.vec3(sp.pos)
                out.f32(sp.opacity)
                out.vec3(sp.scale)
                out.f32(q.x)
                out.f32(q.y)
                out.f32(q.z)
                out.f32(q.w)
                out.vec3(sp.sh_dc)
                for ri in range(k_rest):
                    out.f32(sp.sh_rest[ri])
    if not write_bytes(path, out.data):
        return False

    ref final_st = host.stage.app.resources.get_ptr[StageStateResource]().value()[]
    var meta_json = _build_meta_json(
        host.stage,
        final_world,
        final_renderer,
        final_st,
        reported_fallbacks,
        draw_detail_maps=draw_detail_maps,
    )
    var meta_bytes = List[UInt8](meta_json.as_bytes())
    _ = write_bytes(path + ".meta.json", meta_bytes)
    return True
