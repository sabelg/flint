"""Bake sketch geometry, material maps, lookdev metadata, tweaks, and feature-downgrade manifest into a portable WebGL take."""
from std.collections import Dict
from std.math import isfinite, max, min
from flint.assets.bc_compress import decode_bc6h_hdr, f32_to_uf16_bits
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.core.serial import BlobWriter
from flint.render.aaa_ibl import BakedIblEnvironment
from flint.ecs.world import Entity
from flint.platform.os import write_bytes
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MAT_UV1_SHIFT, MaterialAsset
from flint.render.render_world import RenderWorld, ScalableRenderer
from flint.render.shader_dsl import SHADER_PARAM_MAX_FLOATS, ShaderDsl
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.render.texture_bake import TextureBake
from flint.sketch.host import SketchHostContext
from flint.sketch.stage import Stage3D, StageStateResource, _mesh_signature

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
        var index = Int(slot)
        if index >= len(source.images):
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


def _default_web_surface_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=inp.color,
        roughness=dsl.f32(0.45),
        metallic=dsl.f32(0.0),
        emissive=dsl.vec3_const(0.0, 0.0, 0.0),
        opacity=dsl.f32(1.0),
    )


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
) -> String:
    var mask = downgrade_mask
    var custom_shaders = extra_custom_shaders.copy()
    if len(custom_shaders) == 0 and len(renderer.cpu_surface_shaders) > 0:
        for sh_idx in range(len(renderer.cpu_surface_shaders)):
            var sh_name = renderer.cpu_surface_shaders[sh_idx][0]
            if sh_name.byte_length() == 0:
                sh_name = "surface_" + String(sh_idx)
            var fallback_shader = SurfaceShader(sh_name, _default_web_surface_eval)
            custom_shaders.append(build_custom_shader_web_entry(sh_idx, fallback_shader))
    var has_native_custom_glsl = False
    for i in range(len(custom_shaders)):
        if custom_shaders[i].glsl_es300.byte_length() > 0:
            has_native_custom_glsl = True
            break
    if has_native_custom_glsl:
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
    if renderer.uses_vulkan():
        ref gpu = renderer.gpu_slot[0]
        if gpu.enable_froxel_fog:
            fog_enabled = True
            fog_density = gpu.fog_density
            fog_color = gpu.fog_albedo
        if gpu.bloom_intensity > Float32(0.001):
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
    if (mask & DOWNGRADE_WATER) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "water",
            "approximated",
            "Water plane ripples and Fresnel reflection approximated in WebGL2",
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
    if (mask & DOWNGRADE_BLOOM) != 0:
        _append_downgrade(
            downgrades,
            dcount,
            "bloom",
            "approximated",
            "Multi-mip HDR bloom approximated with post-tonemap highlight bloom",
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
    out += ', "downgrades": ' + downgrades
    if has_native_custom_glsl:
        out += ', "custom_shader_native_webgl2": true'
        out += ', "custom_shader_glsl": ' + json_quote(custom_shaders[0].glsl_es300)
        out += ', "custom_shaders": ' + _serialize_custom_shaders_json(custom_shaders)
    else:
        out += ', "custom_shader_native_webgl2": false'
        out += ', "custom_shaders": []'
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
                    geometries.u32(UInt32(len(mesh.positions)))
                    for v in mesh.positions:
                        geometries.f32(v)
                    geometries.u32(UInt32(len(mesh.normals)))
                    for n in mesh.normals:
                        geometries.f32(n)
                    geometries.u32(UInt32(len(mesh.texcoords)))
                    for uv in mesh.texcoords:
                        geometries.f32(uv)
                    var vertex_colors = mesh.vertex_count() * 4
                    if len(mesh.colors) == vertex_colors:
                        geometries.u32(UInt32(vertex_colors))
                        geometries.data.extend(mesh.colors.copy())
                    else:
                        geometries.u32(0)
                    geometries.u32(UInt32(len(mesh.indices)))
                    for index in mesh.indices:
                        geometries.u32(UInt32(index))
                    if len(mesh.texcoords1) == mesh.vertex_count() * 2:
                        geometries.u32(UInt32(len(mesh.texcoords1)))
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
                if material >= 0 and material < len(renderer.materials):
                    _report_material_fallbacks(renderer.materials[material], material, renderer, reported_fallbacks)
                    textures.material(draw, renderer.materials[material], renderer.texture_bake)
                else:
                    textures.material(draw, MaterialAsset(), renderer.texture_bake)
                objects += 1
        frames.u32(UInt32(objects))
        frames.data.extend(draw.data.copy())
    if len(mesh_ids) == 0 and not allow_empty:
        print("[Flint Sketch Host] No visible triangle meshes for the browser preview.")
        return False
    var out = BlobWriter()
    out.u32(6)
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
    if not write_bytes(path, out.data):
        return False

    ref final_world = host.stage.app.resources.get_ptr[RenderWorld]().value()[]
    ref final_renderer = host.stage.app.resources.get_ptr[ScalableRenderer]().value()[]
    ref final_st = host.stage.app.resources.get_ptr[StageStateResource]().value()[]
    var meta_json = _build_meta_json(host.stage, final_world, final_renderer, final_st, reported_fallbacks)
    var meta_bytes = List[UInt8](meta_json.as_bytes())
    _ = write_bytes(path + ".meta.json", meta_bytes)
    return True
