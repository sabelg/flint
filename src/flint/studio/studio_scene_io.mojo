"""Flint Studio `.flscn` / `.flscnb` Scene I/O, `SART` Art Metadata & Autosave Framing (`studio_scene_io.mojo`).

Standalone scene I/O helpers extracted from `studio_app.mojo` (zero dependency on `FlintStudioState`):
  - `StudioArtEnvState` & `StudioArtCameraMeta` JSON serialization / deserialization / hashing.
  - Structured `.flscn` JSON composition & extraction of `art_env` and `art_camera`.
  - Versioned `SART` binary metadata chunk composition & extraction for LZ4-packed `.flscnb`.
  - `FLAS` autosave envelope wrap/unwrap, path resolution, profile name validation,
    and canonical binary/POD serialization helpers.
"""
from std.collections import Dict
from std.math import isfinite, max, min
from std.memory import bitcast
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote, json_text
from flint.core.lz4 import lz4_pack, lz4_unpack
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter, fnv64, fourcc
from flint.devtools.tweaks import TWEAK_DEFAULT_PATH
from flint.physics.world import CollisionFilter
from flint.platform.os import file_size, read_bytes


# ============================================================================
# 1. Finite JSON Helpers & `StudioArtEnvState` / `StudioArtCameraMeta`
# ============================================================================

def _f32_json(v: Float32, fallback: Float32 = 0.0) -> String:
    return String(Float64(v if isfinite(v) else fallback))


def _vec3_json_safe(v: Vec3, fallback: Vec3 = Vec3()) -> String:
    return (
        "["
        + _f32_json(v.x, fallback.x)
        + ", "
        + _f32_json(v.y, fallback.y)
        + ", "
        + _f32_json(v.z, fallback.z)
        + "]"
    )


def _read_finite_f32_json(doc: JsonDocument, node: Int, fallback: Float32) -> Float32:
    var v = doc.number(node, Float64(fallback))
    var f = Float32(v)
    if not isfinite(f):
        return fallback
    return f


def _read_finite_vec3_json(doc: JsonDocument, node: Int, fallback: Vec3) -> Vec3:
    if doc.array_size(node) < 3:
        return fallback
    return Vec3(
        _read_finite_f32_json(doc, doc.at(node, 0), fallback.x),
        _read_finite_f32_json(doc, doc.at(node, 1), fallback.y),
        _read_finite_f32_json(doc, doc.at(node, 2), fallback.z),
    )


struct StudioArtCameraMeta(Copyable, ImplicitlyCopyable, Movable):
    """Parsed `art_camera` metadata payload from `.flscn` JSON or `.flscnb` `SART` chunk."""
    var valid: Bool
    var eye: Vec3
    var target: Vec3
    var fov_deg: Float32

    def __init__(
        out self,
        valid: Bool = False,
        eye: Vec3 = Vec3(),
        target: Vec3 = Vec3(),
        fov_deg: Float32 = Float32(52.0),
    ):
        self.valid = valid
        self.eye = eye
        self.target = target
        self.fov_deg = fov_deg


struct StudioArtEnvState(Copyable, Movable):
    """Snapshot of Studio Art MCP mood, sky, fog, rain/wetness, and post-FX state for undo/redo and lazy GPU sync."""
    var has_override: Bool
    var mood_name: String
    var sun_dir: Vec3
    var sun_radiance: Vec3
    var ibl_intensity: Float32
    var exposure: Float32
    var turbidity: Float32
    var solar_intensity: Float32
    var aerial_km_per_unit: Float32
    var cloud_coverage: Float32
    var star_intensity: Float32
    var ground_albedo: Vec3
    var enable_aerial: Bool
    var use_custom_sky_dome: Bool
    var sky_zenith_rgb: Vec3
    var sky_horizon_rgb: Vec3
    var sky_ground_rgb: Vec3
    var sky_sun_lobe_rgb: Vec3
    var sky_top_rgb: UInt32
    var sky_bottom_rgb: UInt32
    var enable_froxel_fog: Bool
    var fog_density: Float32
    var fog_height_falloff: Float32
    var fog_anisotropy_g: Float32
    var fog_base_height_y: Float32
    var fog_albedo: Vec3
    var froxel_far_z: Float32
    var enable_gpu_rain: Bool
    var rain_intensity: Float32
    var weather_wetness: Float32
    var wind_velocity: Vec3
    var bloom_intensity: Float32
    var bloom_threshold: Float32
    var glare_streak_strength: Float32
    var grade_saturation: Float32
    var grade_contrast: Float32
    var vignette_strength: Float32
    var sun_shadow_softness: Float32

    def __init__(out self):
        self.has_override = False
        self.mood_name = String("default")
        self.sun_dir = Vec3(0.46, 0.58, -0.67).normalized()
        self.sun_radiance = Vec3(3.2, 3.0, 2.75)
        self.ibl_intensity = Float32(1.0)
        self.exposure = Float32(1.08)
        self.turbidity = Float32(1.2)
        self.solar_intensity = Float32(6.0)
        self.aerial_km_per_unit = Float32(0.005)
        self.cloud_coverage = Float32(0.28)
        self.star_intensity = Float32(0.0)
        self.ground_albedo = Vec3(0.18, 0.16, 0.14)
        self.enable_aerial = True
        self.use_custom_sky_dome = False
        self.sky_zenith_rgb = Vec3(0.0, 0.0, 0.0)
        self.sky_horizon_rgb = Vec3(0.0, 0.0, 0.0)
        self.sky_ground_rgb = Vec3(0.02, 0.02, 0.03)
        self.sky_sun_lobe_rgb = Vec3(1.0, 1.0, 1.0)
        self.sky_top_rgb = UInt32(0x101828)
        self.sky_bottom_rgb = UInt32(0x1E2D46)
        self.enable_froxel_fog = False
        self.fog_density = Float32(0.008)
        self.fog_height_falloff = Float32(0.08)
        self.fog_anisotropy_g = Float32(0.72)
        self.fog_base_height_y = Float32(0.0)
        self.fog_albedo = Vec3(0.88, 0.91, 0.96)
        self.froxel_far_z = Float32(180.0)
        self.enable_gpu_rain = False
        self.rain_intensity = Float32(0.0)
        self.weather_wetness = Float32(0.0)
        self.wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.bloom_intensity = Float32(0.08)
        self.bloom_threshold = Float32(0.90)
        self.glare_streak_strength = Float32(0.0)
        self.grade_saturation = Float32(1.0)
        self.grade_contrast = Float32(1.0)
        self.vignette_strength = Float32(0.0)
        self.sun_shadow_softness = Float32(0.005)

    def hash64(self) -> UInt64:
        var w = BlobWriter()
        w.integer(1 if self.has_override else 0)
        w.text(self.mood_name)
        w.vec3(self.sun_dir)
        w.vec3(self.sun_radiance)
        w.f32(self.ibl_intensity)
        w.f32(self.exposure)
        w.f32(self.turbidity)
        w.f32(self.solar_intensity)
        w.f32(self.aerial_km_per_unit)
        w.f32(self.cloud_coverage)
        w.f32(self.star_intensity)
        w.vec3(self.ground_albedo)
        w.integer(1 if self.enable_aerial else 0)
        w.integer(1 if self.use_custom_sky_dome else 0)
        w.vec3(self.sky_zenith_rgb)
        w.vec3(self.sky_horizon_rgb)
        w.vec3(self.sky_ground_rgb)
        w.vec3(self.sky_sun_lobe_rgb)
        w.u32(self.sky_top_rgb)
        w.u32(self.sky_bottom_rgb)
        w.integer(1 if self.enable_froxel_fog else 0)
        w.f32(self.fog_density)
        w.f32(self.fog_height_falloff)
        w.f32(self.fog_anisotropy_g)
        w.f32(self.fog_base_height_y)
        w.vec3(self.fog_albedo)
        w.f32(self.froxel_far_z)
        w.integer(1 if self.enable_gpu_rain else 0)
        w.f32(self.rain_intensity)
        w.f32(self.weather_wetness)
        w.vec3(self.wind_velocity)
        w.f32(self.bloom_intensity)
        w.f32(self.bloom_threshold)
        w.f32(self.glare_streak_strength)
        w.f32(self.grade_saturation)
        w.f32(self.grade_contrast)
        w.f32(self.vignette_strength)
        w.f32(self.sun_shadow_softness)
        return fnv64(w.data)

    def write_json(self) -> String:
        var s = String("{")
        s += '"has_override": ' + ("true" if self.has_override else "false")
        s += ', "mood_name": ' + json_quote(self.mood_name)
        s += ', "sun_dir": ' + _vec3_json_safe(self.sun_dir, Vec3(0.46, 0.58, -0.67).normalized())
        s += ', "sun_radiance": ' + _vec3_json_safe(self.sun_radiance, Vec3(3.2, 3.0, 2.75))
        s += ', "ibl_intensity": ' + _f32_json(self.ibl_intensity, Float32(1.0))
        s += ', "exposure": ' + _f32_json(self.exposure, Float32(1.08))
        s += ', "turbidity": ' + _f32_json(self.turbidity, Float32(1.2))
        s += ', "solar_intensity": ' + _f32_json(self.solar_intensity, Float32(6.0))
        s += ', "aerial_km_per_unit": ' + _f32_json(self.aerial_km_per_unit, Float32(0.005))
        s += ', "cloud_coverage": ' + _f32_json(self.cloud_coverage, Float32(0.28))
        s += ', "star_intensity": ' + _f32_json(self.star_intensity, Float32(0.0))
        s += ', "ground_albedo": ' + _vec3_json_safe(self.ground_albedo, Vec3(0.18, 0.16, 0.14))
        s += ', "enable_aerial": ' + ("true" if self.enable_aerial else "false")
        s += ', "use_custom_sky_dome": ' + ("true" if self.use_custom_sky_dome else "false")
        s += ', "sky_zenith_rgb": ' + _vec3_json_safe(self.sky_zenith_rgb)
        s += ', "sky_horizon_rgb": ' + _vec3_json_safe(self.sky_horizon_rgb)
        s += ', "sky_ground_rgb": ' + _vec3_json_safe(self.sky_ground_rgb, Vec3(0.02, 0.02, 0.03))
        s += ', "sky_sun_lobe_rgb": ' + _vec3_json_safe(self.sky_sun_lobe_rgb, Vec3(1.0, 1.0, 1.0))
        s += ', "sky_top_rgb": ' + String(UInt64(self.sky_top_rgb))
        s += ', "sky_bottom_rgb": ' + String(UInt64(self.sky_bottom_rgb))
        s += ', "enable_froxel_fog": ' + ("true" if self.enable_froxel_fog else "false")
        s += ', "fog_density": ' + _f32_json(self.fog_density, Float32(0.008))
        s += ', "fog_height_falloff": ' + _f32_json(self.fog_height_falloff, Float32(0.08))
        s += ', "fog_anisotropy_g": ' + _f32_json(self.fog_anisotropy_g, Float32(0.72))
        s += ', "fog_base_height_y": ' + _f32_json(self.fog_base_height_y, Float32(0.0))
        s += ', "fog_albedo": ' + _vec3_json_safe(self.fog_albedo, Vec3(0.88, 0.91, 0.96))
        s += ', "froxel_far_z": ' + _f32_json(self.froxel_far_z, Float32(180.0))
        s += ', "enable_gpu_rain": ' + ("true" if self.enable_gpu_rain else "false")
        s += ', "rain_intensity": ' + _f32_json(self.rain_intensity, Float32(0.0))
        s += ', "weather_wetness": ' + _f32_json(self.weather_wetness, Float32(0.0))
        s += ', "wind_velocity": ' + _vec3_json_safe(self.wind_velocity)
        s += ', "bloom_intensity": ' + _f32_json(self.bloom_intensity, Float32(0.08))
        s += ', "bloom_threshold": ' + _f32_json(self.bloom_threshold, Float32(0.90))
        s += ', "glare_streak_strength": ' + _f32_json(self.glare_streak_strength, Float32(0.0))
        s += ', "grade_saturation": ' + _f32_json(self.grade_saturation, Float32(1.0))
        s += ', "grade_contrast": ' + _f32_json(self.grade_contrast, Float32(1.0))
        s += ', "vignette_strength": ' + _f32_json(self.vignette_strength, Float32(0.0))
        s += ', "sun_shadow_softness": ' + _f32_json(self.sun_shadow_softness, Float32(0.005))
        s += "}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) -> Self:
        var ae = Self()
        if node < 0 or node >= len(doc.nodes) or doc.nodes[node].kind != 5:
            return ae^
        ae.has_override = doc.boolean(doc.object_get(node, "has_override"), ae.has_override)
        ae.mood_name = doc.text(doc.object_get(node, "mood_name"), ae.mood_name)
        var raw_dir = _read_finite_vec3_json(doc, doc.object_get(node, "sun_dir"), ae.sun_dir)
        var raw_dir_lsq = raw_dir.length_squared()
        ae.sun_dir = raw_dir.normalized() if (isfinite(raw_dir_lsq) and raw_dir_lsq > Float32(1.0e-8)) else ae.sun_dir
        ae.sun_radiance = _read_finite_vec3_json(doc, doc.object_get(node, "sun_radiance"), ae.sun_radiance)
        ae.ibl_intensity = _read_finite_f32_json(doc, doc.object_get(node, "ibl_intensity"), ae.ibl_intensity)
        ae.exposure = _read_finite_f32_json(doc, doc.object_get(node, "exposure"), ae.exposure)
        ae.turbidity = _read_finite_f32_json(doc, doc.object_get(node, "turbidity"), ae.turbidity)
        ae.solar_intensity = _read_finite_f32_json(doc, doc.object_get(node, "solar_intensity"), ae.solar_intensity)
        ae.aerial_km_per_unit = _read_finite_f32_json(doc, doc.object_get(node, "aerial_km_per_unit"), ae.aerial_km_per_unit)
        ae.cloud_coverage = _read_finite_f32_json(doc, doc.object_get(node, "cloud_coverage"), ae.cloud_coverage)
        ae.star_intensity = _read_finite_f32_json(doc, doc.object_get(node, "star_intensity"), ae.star_intensity)
        ae.ground_albedo = _read_finite_vec3_json(doc, doc.object_get(node, "ground_albedo"), ae.ground_albedo)
        ae.enable_aerial = doc.boolean(doc.object_get(node, "enable_aerial"), ae.enable_aerial)
        ae.use_custom_sky_dome = doc.boolean(doc.object_get(node, "use_custom_sky_dome"), ae.use_custom_sky_dome)
        ae.sky_zenith_rgb = _read_finite_vec3_json(doc, doc.object_get(node, "sky_zenith_rgb"), ae.sky_zenith_rgb)
        ae.sky_horizon_rgb = _read_finite_vec3_json(doc, doc.object_get(node, "sky_horizon_rgb"), ae.sky_horizon_rgb)
        ae.sky_ground_rgb = _read_finite_vec3_json(doc, doc.object_get(node, "sky_ground_rgb"), ae.sky_ground_rgb)
        ae.sky_sun_lobe_rgb = _read_finite_vec3_json(doc, doc.object_get(node, "sky_sun_lobe_rgb"), ae.sky_sun_lobe_rgb)
        ae.sky_top_rgb = UInt32(doc.u64(doc.object_get(node, "sky_top_rgb"), UInt64(ae.sky_top_rgb)) & UInt64(0xFFFFFFFF))
        ae.sky_bottom_rgb = UInt32(doc.u64(doc.object_get(node, "sky_bottom_rgb"), UInt64(ae.sky_bottom_rgb)) & UInt64(0xFFFFFFFF))
        ae.enable_froxel_fog = doc.boolean(doc.object_get(node, "enable_froxel_fog"), ae.enable_froxel_fog)
        ae.fog_density = _read_finite_f32_json(doc, doc.object_get(node, "fog_density"), ae.fog_density)
        ae.fog_height_falloff = _read_finite_f32_json(doc, doc.object_get(node, "fog_height_falloff"), ae.fog_height_falloff)
        ae.fog_anisotropy_g = _read_finite_f32_json(doc, doc.object_get(node, "fog_anisotropy_g"), ae.fog_anisotropy_g)
        ae.fog_base_height_y = _read_finite_f32_json(doc, doc.object_get(node, "fog_base_height_y"), ae.fog_base_height_y)
        ae.fog_albedo = _read_finite_vec3_json(doc, doc.object_get(node, "fog_albedo"), ae.fog_albedo)
        ae.froxel_far_z = _read_finite_f32_json(doc, doc.object_get(node, "froxel_far_z"), ae.froxel_far_z)
        ae.enable_gpu_rain = doc.boolean(doc.object_get(node, "enable_gpu_rain"), ae.enable_gpu_rain)
        ae.rain_intensity = _read_finite_f32_json(doc, doc.object_get(node, "rain_intensity"), ae.rain_intensity)
        ae.weather_wetness = _read_finite_f32_json(doc, doc.object_get(node, "weather_wetness"), ae.weather_wetness)
        ae.wind_velocity = _read_finite_vec3_json(doc, doc.object_get(node, "wind_velocity"), ae.wind_velocity)
        ae.bloom_intensity = _read_finite_f32_json(doc, doc.object_get(node, "bloom_intensity"), ae.bloom_intensity)
        ae.bloom_threshold = _read_finite_f32_json(doc, doc.object_get(node, "bloom_threshold"), ae.bloom_threshold)
        ae.glare_streak_strength = _read_finite_f32_json(doc, doc.object_get(node, "glare_streak_strength"), ae.glare_streak_strength)
        ae.grade_saturation = _read_finite_f32_json(doc, doc.object_get(node, "grade_saturation"), ae.grade_saturation)
        ae.grade_contrast = _read_finite_f32_json(doc, doc.object_get(node, "grade_contrast"), ae.grade_contrast)
        ae.vignette_strength = _read_finite_f32_json(doc, doc.object_get(node, "vignette_strength"), ae.vignette_strength)
        ae.sun_shadow_softness = _read_finite_f32_json(doc, doc.object_get(node, "sun_shadow_softness"), ae.sun_shadow_softness)
        return ae^


# ============================================================================
# 2. `.flscn` JSON & `.flscnb` `SART` Art Metadata Composition / Extraction
# ============================================================================

def format_art_camera_json(eye: Vec3, target: Vec3, fov_deg: Float32) -> String:
    return (
        '{"eye": '
        + _vec3_json_safe(eye, Vec3(-6.5, 4.2, -9.5))
        + ', "target": '
        + _vec3_json_safe(target, Vec3(0.0, 0.9, 1.0))
        + ', "fov_deg": '
        + _f32_json(fov_deg, Float32(52.0))
        + "}"
    )


def parse_art_camera_json(
    doc: JsonDocument,
    cam_node: Int,
    fallback_eye: Vec3,
    fallback_target: Vec3,
    fallback_fov: Float32,
) -> StudioArtCameraMeta:
    if cam_node < 0 or cam_node >= len(doc.nodes) or doc.nodes[cam_node].kind != 5:
        return StudioArtCameraMeta(False, fallback_eye, fallback_target, fallback_fov)
    var eye = _read_finite_vec3_json(doc, doc.object_get(cam_node, "eye"), fallback_eye)
    var tgt = _read_finite_vec3_json(doc, doc.object_get(cam_node, "target"), fallback_target)
    var fov = _read_finite_f32_json(doc, doc.object_get(cam_node, "fov_deg"), fallback_fov)
    var cam_lsq = (tgt - eye).length_squared()
    if isfinite(cam_lsq) and cam_lsq > Float32(1.0e-8):
        var clamped_fov = max(Float32(10.0), min(Float32(150.0), fov))
        return StudioArtCameraMeta(True, eye, tgt, clamped_fov)
    return StudioArtCameraMeta(False, fallback_eye, fallback_target, fallback_fov)


def compose_flscn_with_art_json(
    base_bytes: List[UInt8],
    art_env: StudioArtEnvState,
    eye: Vec3,
    target: Vec3,
    fov_deg: Float32,
) -> Tuple[Bool, List[UInt8]]:
    """Builds a structured `.flscn` JSON object combining parsed scene keys with `art_env` & `art_camera`."""
    var doc = parse_json(base_bytes)
    if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
        return (False, List[UInt8]())
    ref root_node = doc.nodes[doc.root]
    var out = String("{\n")
    var wrote = 0
    for i in range(len(root_node.keys)):
        var k = root_node.keys[i]
        if k == "art_env" or k == "art_camera":
            continue
        if wrote > 0:
            out += ",\n"
        out += "  " + json_quote(k) + ": " + json_text(doc, root_node.children[i])
        wrote += 1
    if wrote > 0:
        out += ",\n"
    out += '  "art_env": ' + art_env.write_json()
    out += ',\n  "art_camera": ' + format_art_camera_json(eye, target, fov_deg) + "\n}\n"
    var out_bytes = List[UInt8](out.as_bytes())
    var probe = parse_json(out_bytes)
    if not probe.valid or probe.root < 0 or probe.nodes[probe.root].kind != 5:
        return (False, List[UInt8]())
    return (True, out_bytes^)


def parse_art_meta_from_json_nodes(
    doc: JsonDocument,
    env_node: Int,
    cam_node: Int,
    fallback_eye: Vec3,
    fallback_target: Vec3,
    fallback_fov: Float32,
) -> Tuple[StudioArtEnvState, StudioArtCameraMeta]:
    var env = (
        StudioArtEnvState.read_json(doc, env_node)
        if (env_node >= 0 and env_node < len(doc.nodes) and doc.nodes[env_node].kind == 5)
        else StudioArtEnvState()
    )
    var cam = parse_art_camera_json(doc, cam_node, fallback_eye, fallback_target, fallback_fov)
    return (env^, cam)


def compose_flscnb_with_art_meta(
    base_packed: List[UInt8],
    art_env: StudioArtEnvState,
    eye: Vec3,
    target: Vec3,
    fov_deg: Float32,
) -> Tuple[Bool, List[UInt8]]:
    """Appends a versioned `SART` binary metadata chunk carrying `art_env` and `art_camera` into `.flscnb`."""
    var raw = lz4_unpack(base_packed)
    if len(raw) == 0:
        return (False, List[UInt8]())
    var mw = BlobWriter()
    mw.begin(fourcc("SART"), 1)
    mw.text(art_env.write_json())
    mw.text(format_art_camera_json(eye, target, fov_deg))
    mw.end()
    var combined = List[UInt8](capacity=len(raw) + len(mw.data))
    for i in range(len(raw)):
        combined.append(raw[i])
    for i in range(len(mw.data)):
        combined.append(mw.data[i])
    var packed = lz4_pack(combined)
    if len(packed) == 0:
        return (False, List[UInt8]())
    return (True, packed^)


def parse_art_meta_from_flscnb_bytes(
    packed: List[UInt8],
    fallback_eye: Vec3,
    fallback_target: Vec3,
    fallback_fov: Float32,
) -> Tuple[StudioArtEnvState, StudioArtCameraMeta]:
    """Reads optional trailing `SART` v1 metadata chunk from `.flscnb` (resets `art_env` if absent)."""
    var unpacked = lz4_unpack(packed)
    if len(unpacked) == 0:
        return (StudioArtEnvState(), StudioArtCameraMeta(False, fallback_eye, fallback_target, fallback_fov))
    var mr = BlobReader(unpacked^)
    try:
        _ = mr.skip_blob()  # Skip primary SCENE_BIN_MAGIC chunk
        var sart_tag = fourcc("SART")
        if mr.remaining() >= 12 and mr.peek_tag() == sart_tag:
            _ = mr.enter(sart_tag, 1)
            var env_str = mr.text()
            var cam_str = mr.text()
            mr.leave()
            var env_bytes = List[UInt8](env_str.as_bytes())
            var env_doc = parse_json(env_bytes)
            var env = (
                StudioArtEnvState.read_json(env_doc, env_doc.root)
                if (env_doc.valid and env_doc.root >= 0 and env_doc.nodes[env_doc.root].kind == 5)
                else StudioArtEnvState()
            )
            var cam_bytes = List[UInt8](cam_str.as_bytes())
            var cam_doc = parse_json(cam_bytes)
            var cam = (
                parse_art_camera_json(cam_doc, cam_doc.root, fallback_eye, fallback_target, fallback_fov)
                if (cam_doc.valid and cam_doc.root >= 0)
                else StudioArtCameraMeta(False, fallback_eye, fallback_target, fallback_fov)
            )
            return (env^, cam)
    except:
        pass
    return (StudioArtEnvState(), StudioArtCameraMeta(False, fallback_eye, fallback_target, fallback_fov))


def raw_starts_with_json_object(raw: List[UInt8]) -> Bool:
    for i in range(len(raw)):
        var b = raw[i]
        if b == UInt8(32) or b == UInt8(9) or b == UInt8(10) or b == UInt8(13):
            continue
        return b == UInt8(123)  # '{'
    return False


# ============================================================================
# 3. `FLAS` Autosave Framing, Scene Paths & Packaging Helpers
# ============================================================================

def wrap_autosave_payload(source: String, payload: List[UInt8]) -> List[UInt8]:
    """Autosave file: `FLAS`, u32 LE length + the scene path it belongs to, then the `.flscnb` bytes."""
    var sb = source.as_bytes()
    var out = List[UInt8](capacity=8 + len(sb) + len(payload))
    for c in String("FLAS").as_bytes():
        out.append(c)
    var n = UInt32(len(sb))
    for k in range(4):
        out.append(UInt8((n >> UInt32(8 * k)) & UInt32(255)))
    for c in sb:
        out.append(c)
    for k in range(len(payload)):
        out.append(payload[k])
    return out^


def unwrap_autosave_payload(raw: List[UInt8]) -> Tuple[Bool, String, List[UInt8]]:
    """(valid, source scene path, `.flscnb` bytes) of an autosave file."""
    if len(raw) < 8 or raw[0] != 70 or raw[1] != 76 or raw[2] != 65 or raw[3] != 83:  # "FLAS"
        return (False, String(""), List[UInt8]())
    var n = Int(raw[4]) | (Int(raw[5]) << 8) | (Int(raw[6]) << 16) | (Int(raw[7]) << 24)
    if n < 0 or 8 + n > len(raw):
        return (False, String(""), List[UInt8]())
    var src = String(unsafe_from_utf8=raw[8 : 8 + n])
    var payload = List[UInt8](capacity=len(raw) - 8 - n)
    for k in range(8 + n, len(raw)):
        payload.append(raw[k])
    return (True, src^, payload^)


def untitled_save_suggestion(project_root: String) -> String:
    """A Save As default for an untitled scene that names no existing file."""
    var root = project_root if project_root.byte_length() > 0 else String(".")
    var base = root + "/scenes/untitled"
    var cand = base + ".flscnb"
    var n = 2
    while file_size(cand) >= 0 and n < 1000:
        cand = base + "-" + String(n) + ".flscnb"
        n += 1
    return cand


def resolve_default_scene_path(project_root: String) -> String:
    var root = project_root
    while root.byte_length() > 1 and root.endswith("/"):
        var trimmed = String(root[byte=0 : root.byte_length() - 1])
        root = trimmed
    if root.byte_length() > 0:
        var assets_main = root + "/assets/main.flscn"
        if file_size(assets_main) > 0:
            return assets_main
        var scenes_main = root + "/scenes/main.flscn"
        if file_size(scenes_main) > 0:
            return scenes_main
        return root + "/scenes/studio_scene.flscn"
    if file_size("assets/main.flscn") > 0:
        return "assets/main.flscn"
    return "scenes/studio_scene.flscn"


def resolve_scene_io_path(path: String, scene_file_path: String, project_root: String) -> String:
    var target = path if path.byte_length() > 0 else scene_file_path
    if (
        path.byte_length() > 0
        and not path.startswith("/")
        and project_root.byte_length() > 0
        and not path.startswith(project_root)
    ):
        target = project_root + "/" + path
    return target


def studio_tweaks_cfg_path(project_root: String) -> String:
    if project_root.byte_length() == 0:
        return TWEAK_DEFAULT_PATH
    var root = project_root
    while root.byte_length() > 1 and root.endswith("/"):
        var trimmed = String(root[byte=0 : root.byte_length() - 1])
        root = trimmed^
    return root + "/" + TWEAK_DEFAULT_PATH


def scene_display_name(path: String) -> String:
    if path.byte_length() == 0:
        return String("Untitled")
    var start = 0
    for i in range(path.byte_length()):
        if path.as_bytes()[i] == 47:
            start = i + 1
    return String(path[byte=start:])


def is_valid_profile_name(name: String) -> Bool:
    if name.byte_length() == 0:
        return False
    for b in name.as_bytes():
        var ok = (
            (b >= 97 and b <= 122)
            or (b >= 65 and b <= 90)
            or (b >= 48 and b <= 57)
            or b == 95
            or b == 45
        )
        if not ok:
            return False
    return True


def read_package_log_tail(log_path: String) -> String:
    var raw = read_bytes(log_path)
    if len(raw) == 0:
        return String("")
    var start = max(0, len(raw) - 512)
    var out = List[UInt8]()
    for i in range(start, len(raw)):
        var b = raw[i]
        if b == 10 or b == 13:
            if len(out) > 0 and out[len(out) - 1] != 32:
                out.append(32)
        elif b >= 32 and b < 127:
            out.append(b)
    return String(unsafe_from_utf8=out)


# ============================================================================
# 4. Low-Level Binary Blob, CollisionFilter & POD Field Serialization Helpers
# ============================================================================

def _copy_str_u64_dict(src: Dict[String, UInt64]) -> Dict[String, UInt64]:
    var dst = Dict[String, UInt64]()
    for item in src.items():
        dst[item.key] = item.value
    return dst^


def _write_blob_bytes(mut out: BlobWriter, data: List[UInt8]):
    out.u32(UInt32(len(data)))
    for i in range(len(data)):
        out.u8(data[i])


def _read_blob_bytes(mut r: BlobReader) -> List[UInt8]:
    var n = Int(r.u32())
    if n < 0 or r.failed:
        return List[UInt8]()
    var rem = r.limit() - r.offset
    if n > rem:
        r.failed = True
        return List[UInt8]()
    var buf = List[UInt8](capacity=n)
    for _ in range(n):
        buf.append(r.u8())
    return buf^


def _write_filter_canon(mut out: BlobWriter, f: CollisionFilter):
    out.u32(f.category)
    out.u32(f.mask)
    out.integer(Int(f.group))


def _studio_pod_read_u8(base_ptr: Int, offset: Int) -> UInt8:
    return Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=base_ptr + offset)[unsafe_offset=0]


def _studio_pod_write_u8(base_ptr: Int, offset: Int, val: UInt8):
    Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base_ptr + offset)[unsafe_offset=0] = val


def _studio_pod_read_u32(base_ptr: Int, offset: Int) -> UInt32:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=base_ptr + offset)
    return (
        UInt32(p[unsafe_offset=0])
        | (UInt32(p[unsafe_offset=1]) << 8)
        | (UInt32(p[unsafe_offset=2]) << 16)
        | (UInt32(p[unsafe_offset=3]) << 24)
    )


def _studio_pod_write_u32(base_ptr: Int, offset: Int, val: UInt32):
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base_ptr + offset)
    p[unsafe_offset=0] = UInt8(val & 0xFF)
    p[unsafe_offset=1] = UInt8((val >> 8) & 0xFF)
    p[unsafe_offset=2] = UInt8((val >> 16) & 0xFF)
    p[unsafe_offset=3] = UInt8((val >> 24) & 0xFF)


def _studio_pod_read_i32(base_ptr: Int, offset: Int) -> Int32:
    return bitcast[DType.int32](_studio_pod_read_u32(base_ptr, offset))


def _studio_pod_write_i32(base_ptr: Int, offset: Int, val: Int32):
    _studio_pod_write_u32(base_ptr, offset, bitcast[DType.uint32](val))


def _studio_pod_read_u64(base_ptr: Int, offset: Int) -> UInt64:
    var lo = UInt64(_studio_pod_read_u32(base_ptr, offset))
    var hi = UInt64(_studio_pod_read_u32(base_ptr, offset + 4))
    return lo | (hi << 32)


def _studio_pod_write_u64(base_ptr: Int, offset: Int, val: UInt64):
    _studio_pod_write_u32(base_ptr, offset, UInt32(val & 0xFFFFFFFF))
    _studio_pod_write_u32(base_ptr, offset + 4, UInt32((val >> 32) & 0xFFFFFFFF))


def _studio_pod_read_i64(base_ptr: Int, offset: Int) -> Int64:
    return bitcast[DType.int64](_studio_pod_read_u64(base_ptr, offset))


def _studio_pod_write_i64(base_ptr: Int, offset: Int, val: Int64):
    _studio_pod_write_u64(base_ptr, offset, bitcast[DType.uint64](val))


def _studio_pod_read_f32(base_ptr: Int, offset: Int) -> Float32:
    var v = bitcast[DType.float32](_studio_pod_read_u32(base_ptr, offset))
    return v if isfinite(v) else Float32(0.0)


def _studio_pod_write_f32(base_ptr: Int, offset: Int, val: Float32):
    var safe = val if isfinite(val) else Float32(0.0)
    _studio_pod_write_u32(base_ptr, offset, bitcast[DType.uint32](safe))


def _parse_signed_int64(raw: String) -> Tuple[Bool, Int64]:
    var sb = raw.as_bytes()
    var lo = 0
    var hi = len(sb)
    while lo < hi and (sb[lo] == 32 or sb[lo] == 9 or sb[lo] == 10 or sb[lo] == 13):
        lo += 1
    while hi > lo and (sb[hi - 1] == 32 or sb[hi - 1] == 9 or sb[hi - 1] == 10 or sb[hi - 1] == 13):
        hi -= 1
    if lo >= hi:
        return (False, Int64(0))
    var neg = False
    if sb[lo] == 45:
        neg = True
        lo += 1
    elif sb[lo] == 43:
        lo += 1
    if lo >= hi:
        return (False, Int64(0))
    var limit = UInt64(9223372036854775808) if neg else UInt64(9223372036854775807)
    var acc = UInt64(0)
    while lo < hi:
        var b = sb[lo]
        if b < 48 or b > 57:
            return (False, Int64(0))
        var d = UInt64(b - 48)
        if acc > (limit - d) // UInt64(10):
            return (False, Int64(0))
        acc = acc * UInt64(10) + d
        lo += 1
    if neg:
        if acc == UInt64(9223372036854775808):
            return (True, Int64(-9223372036854775807) - Int64(1))
        return (True, -Int64(acc))
    return (True, Int64(acc))


def _is_internal_structural_component(name: String) -> Bool:
    return (
        name == "GlobalTransform"
        or name == "PrevGlobalTransform"
        or name == "Parent"
        or name == "Children"
        or name == "HierarchyDepth"
        or name == "StudioEntityMetaComponent"
        or name == "StudioEditorIdComponent"
        or name == "UnknownComponentsComponent"
    )


# ============================================================================
# Background-Safe Incremental Delta Autosave Framing (`FLAD` v1)
# ============================================================================

comptime AUTOSAVE_DELTA_FOURCC: UInt32 = fourcc("FLAD")
comptime AUTOSAVE_DELTA_VERSION: UInt32 = 1


def wrap_incremental_autosave_delta(
    base_scene_hash: UInt64,
    seq: UInt64,
    edlt_v2_batch: List[UInt8],
) -> List[UInt8]:
    """Frames an `EDLT` v2 delta batch inside an integrity-checked `FLAD` v1 autosave record."""
    var w = BlobWriter()
    w.begin(AUTOSAVE_DELTA_FOURCC, Int(AUTOSAVE_DELTA_VERSION))
    w.u64(base_scene_hash)
    w.u64(seq)
    var payload_hash = fnv64(edlt_v2_batch)
    w.u64(payload_hash)
    w.u32(UInt32(len(edlt_v2_batch)))
    for i in range(len(edlt_v2_batch)):
        w.u8(edlt_v2_batch[i])
    w.end()
    var out = List[UInt8]()
    swap(out, w.data)
    return out^


def unwrap_incremental_autosave_delta(
    raw: List[UInt8],
) -> Tuple[Bool, UInt64, UInt64, List[UInt8]]:
    """Unwraps and FNV64-verifies an `FLAD` v1 incremental autosave record.
    Returns `(ok, base_scene_hash, seq, edlt_v2_batch)`."""
    if len(raw) < 32:
        return (False, UInt64(0), UInt64(0), List[UInt8]())
    var r = BlobReader(raw.copy())
    try:
        _ = r.enter(AUTOSAVE_DELTA_FOURCC, Int(AUTOSAVE_DELTA_VERSION))
        var base_hash = r.u64()
        var seq = r.u64()
        var expected_hash = r.u64()
        var n = Int(r.u32())
        if r.failed or n < 0 or n > len(raw):
            return (False, UInt64(0), UInt64(0), List[UInt8]())
        var payload = List[UInt8](capacity=n)
        for _ in range(n):
            payload.append(r.u8())
        r.leave()
        if r.failed or fnv64(payload) != expected_hash:
            return (False, UInt64(0), UInt64(0), List[UInt8]())
        return (True, base_hash, seq, payload^)
    except:
        return (False, UInt64(0), UInt64(0), List[UInt8]())


struct IncrementalAutosaveJournal(Copyable, Movable):
    """Append-only background-safe incremental delta autosave journal (`FLAD` frames)."""
    var base_scene_hash: UInt64
    var next_seq: UInt64
    var frames: List[List[UInt8]]
    var total_bytes: Int

    def __init__(out self, base_scene_hash: UInt64 = 0):
        self.base_scene_hash = base_scene_hash
        self.next_seq = 1
        self.frames = List[List[UInt8]]()
        self.total_bytes = 0

    def __init__(out self, *, copy: Self):
        self.base_scene_hash = copy.base_scene_hash
        self.next_seq = copy.next_seq
        self.frames = List[List[UInt8]](capacity=len(copy.frames))
        for i in range(len(copy.frames)):
            self.frames.append(copy.frames[i].copy())
        self.total_bytes = copy.total_bytes

    def append_delta_batch(mut self, edlt_v2_batch: List[UInt8]) -> UInt64:
        var seq = self.next_seq
        self.next_seq += 1
        var framed = wrap_incremental_autosave_delta(self.base_scene_hash, seq, edlt_v2_batch)
        self.total_bytes += len(framed)
        self.frames.append(framed^)
        return seq

    def clear(mut self, new_base_scene_hash: UInt64):
        self.base_scene_hash = new_base_scene_hash
        self.next_seq = 1
        self.frames.clear()
        self.total_bytes = 0

    def frame_count(self) -> Int:
        return len(self.frames)
