"""Scene & Tweak Serialization Helpers (`flint.sketch.stage_serial`).

Extracted from `flint.sketch.stage`: JSON/TweakPanel export, Studio `art_env` JSON
formatting, and `.flscn` scene export helpers.
"""
from std.collections import List
from std.math import isfinite
from flint.assets.json import parse_json
from flint.assets.json_write import json_quote, json_text
from flint.core.math import Vec3
from flint.ui.tweaks import (
    TWEAK_ACTION,
    TWEAK_CHOICE,
    TWEAK_INTEGER,
    TWEAK_NUMBER,
    TWEAK_TOGGLE,
    TweakPanel,
)
from flint.ecs.world import Entity, World
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.render.plugin import EnvironmentComponent, register_render_codecs
from flint.render.render_world import ScalableRenderer
from flint.scene.scene import ComponentRegistry, Scene
from flint.sketch.camera import StageCamera
from flint.sketch.objects import StageObjects


def _stage_f32_json(v: Float32, fallback: Float32 = 0.0) -> String:
    return String(Float64(v if isfinite(v) else fallback))


def _stage_vec3_json(v: Vec3, fallback: Vec3 = Vec3()) -> String:
    return (
        "["
        + _stage_f32_json(v.x, fallback.x)
        + ", "
        + _stage_f32_json(v.y, fallback.y)
        + ", "
        + _stage_f32_json(v.z, fallback.z)
        + "]"
    )


def _stage_group_of(name: String) -> String:
    var dot = name.find(".").or_else(-1)
    return String(name[byte=0:dot]) if dot > 0 else String("general")


def _stage_label_of(name: String) -> String:
    var dot = name.find(".").or_else(-1)
    var short = String(name[byte = dot + 1 :]) if dot >= 0 else name
    return short.replace("_", " ")


def _stage_entity_meta_json(name: String, visible: Bool) -> String:
    return (
        '{"name": '
        + json_quote(name)
        + ', "locked": false, "mesh_handle_packed": 0, "material_handle_packed": 0'
        + ', "collider_kind": 0, "collider_half_extents": [0.5, 0.5, 0.5]'
        + ', "restitution": 0.32, "friction": 0.55, "bvh_slot": -1'
        + ', "enabled": true, "visible": '
        + ("true" if visible else "false")
        + "}"
    )


def export_web_tweaks_json_impl(panel: TweakPanel) -> String:
    """Exports all registered `TweakPanel` controls (sliders, toggles, choices, colors, vec3s) as declarative JSON."""
    ref tweaks = panel.tweaks
    var n = len(tweaks)
    var out = String('{"version": 1, "controls": [')
    var wrote = 0
    var i = 0
    while i < n:
        ref t0 = tweaks[i]
        var handled = False
        if (
            i + 2 < n
            and t0.kind == TWEAK_NUMBER
            and tweaks[i + 1].kind == TWEAK_NUMBER
            and tweaks[i + 2].kind == TWEAK_NUMBER
        ):
            if t0.name.endswith(".r"):
                var base = String(t0.name[byte = 0 : t0.name.byte_length() - 2])
                if (
                    tweaks[i + 1].name == base + ".g"
                    and tweaks[i + 2].name == base + ".b"
                    and t0.min_value == Float32(0.0)
                    and t0.max_value == Float32(1.0)
                ):
                    if wrote > 0:
                        out += ", "
                    out += (
                        '{"id": '
                        + String(i)
                        + ', "name": '
                        + json_quote(base)
                        + ', "group": '
                        + json_quote(_stage_group_of(base))
                        + ', "label": '
                        + json_quote(_stage_label_of(base))
                        + ', "kind": "color", "value": ['
                        + _stage_f32_json(t0.value, Float32(1.0))
                        + ", "
                        + _stage_f32_json(tweaks[i + 1].value, Float32(1.0))
                        + ", "
                        + _stage_f32_json(tweaks[i + 2].value, Float32(1.0))
                        + '], "default": ['
                        + _stage_f32_json(t0.default, Float32(1.0))
                        + ", "
                        + _stage_f32_json(tweaks[i + 1].default, Float32(1.0))
                        + ", "
                        + _stage_f32_json(tweaks[i + 2].default, Float32(1.0))
                        + "]}"
                    )
                    wrote += 1
                    i += 3
                    handled = True
            elif t0.name.endswith(".x"):
                var base = String(t0.name[byte = 0 : t0.name.byte_length() - 2])
                if (
                    tweaks[i + 1].name == base + ".y"
                    and tweaks[i + 2].name == base + ".z"
                    and t0.min_value == tweaks[i + 1].min_value
                    and t0.min_value == tweaks[i + 2].min_value
                    and t0.max_value == tweaks[i + 1].max_value
                    and t0.max_value == tweaks[i + 2].max_value
                ):
                    if wrote > 0:
                        out += ", "
                    out += (
                        '{"id": '
                        + String(i)
                        + ', "name": '
                        + json_quote(base)
                        + ', "group": '
                        + json_quote(_stage_group_of(base))
                        + ', "label": '
                        + json_quote(_stage_label_of(base))
                        + ', "kind": "vec3", "value": ['
                        + _stage_f32_json(t0.value)
                        + ", "
                        + _stage_f32_json(tweaks[i + 1].value)
                        + ", "
                        + _stage_f32_json(tweaks[i + 2].value)
                        + '], "default": ['
                        + _stage_f32_json(t0.default)
                        + ", "
                        + _stage_f32_json(tweaks[i + 1].default)
                        + ", "
                        + _stage_f32_json(tweaks[i + 2].default)
                        + '], "min": '
                        + _stage_f32_json(t0.min_value, Float32(-10.0))
                        + ', "max": '
                        + _stage_f32_json(t0.max_value, Float32(10.0))
                        + ', "step": '
                        + _stage_f32_json(t0.step, Float32(0.0))
                        + "}"
                    )
                    wrote += 1
                    i += 3
                    handled = True
        if not handled:
            if wrote > 0:
                out += ", "
            var kind_str = String("number")
            if t0.kind == TWEAK_INTEGER:
                kind_str = String("integer")
            elif t0.kind == TWEAK_TOGGLE:
                kind_str = String("toggle")
            elif t0.kind == TWEAK_CHOICE:
                kind_str = String("choice")
            elif t0.kind == TWEAK_ACTION:
                kind_str = String("action")
            out += (
                '{"id": '
                + String(i)
                + ', "name": '
                + json_quote(t0.name)
                + ', "group": '
                + json_quote(t0.group())
                + ', "label": '
                + json_quote(t0.label())
                + ', "kind": '
                + json_quote(kind_str)
            )
            if t0.kind == TWEAK_TOGGLE:
                out += ', "value": ' + ("true" if t0.value != 0 else "false")
                out += ', "default": ' + ("true" if t0.default != 0 else "false")
            elif t0.kind == TWEAK_CHOICE:
                out += ', "value": ' + String(Int(t0.value))
                out += ', "default": ' + String(Int(t0.default))
                out += ', "options": ['
                for oi in range(len(t0.options)):
                    if oi > 0:
                        out += ", "
                    out += json_quote(t0.options[oi])
                out += "]"
            elif t0.kind == TWEAK_ACTION:
                out += ', "value": 0, "default": 0'
            else:
                out += ', "value": ' + _stage_f32_json(t0.value)
                out += ', "default": ' + _stage_f32_json(t0.default)
                out += ', "min": ' + _stage_f32_json(t0.min_value)
                out += ', "max": ' + _stage_f32_json(t0.max_value)
                out += ', "step": ' + _stage_f32_json(t0.step)
            out += "}"
            wrote += 1
            i += 1
    out += "]}"
    return out^


def build_art_env_json_impl(
    mood_name: String,
    env_entity: Entity,
    hdri_active: Bool,
    hdri_show_background: Bool,
    world: World,
    rend_opt: Optional[Pointer[ScalableRenderer, ImmAnyOrigin]],
) -> String:
    """Formats a `StudioArtEnvState`-compatible JSON object without importing `flint.studio`."""
    var sun_dir = Vec3(0.46, 0.58, -0.67).normalized()
    var sun_radiance = Vec3(3.2, 3.0, 2.75)
    var ibl_intensity = Float32(1.0)
    var exposure = Float32(1.08)
    var turbidity = Float32(1.2)
    var solar_intensity = Float32(6.0)
    var aerial_km_per_unit = Float32(0.005)
    var cloud_coverage = Float32(0.28)
    var star_intensity = Float32(0.0)
    var ground_albedo = Vec3(0.18, 0.16, 0.14)
    var enable_aerial = True
    var use_custom_sky_dome = False
    var sky_zenith_rgb = Vec3(0.0, 0.0, 0.0)
    var sky_horizon_rgb = Vec3(0.0, 0.0, 0.0)
    var sky_ground_rgb = Vec3(0.02, 0.02, 0.03)
    var sky_sun_lobe_rgb = Vec3(1.0, 1.0, 1.0)
    var sky_top_rgb = UInt32(0x101828)
    var sky_bottom_rgb = UInt32(0x1E2D46)
    var enable_froxel_fog = mood_name == "neon_rain" or mood_name == "moonlit_fog"
    var fog_density = Float32(0.008)
    var fog_height_falloff = Float32(0.08)
    var fog_anisotropy_g = Float32(0.72)
    var fog_base_height_y = Float32(0.0)
    var fog_albedo = Vec3(0.88, 0.91, 0.96)
    var froxel_far_z = Float32(180.0)
    var enable_gpu_rain = mood_name == "neon_rain"
    var rain_intensity = Float32(0.75) if enable_gpu_rain else Float32(0.0)
    var weather_wetness = Float32(0.7) if enable_gpu_rain else Float32(0.0)
    var wind_velocity = Vec3(0.0, 0.0, 0.0)
    var bloom_intensity = Float32(0.08)
    var bloom_threshold = Float32(0.90)
    var glare_streak_strength = Float32(0.0)
    var grade_saturation = Float32(1.0)
    var grade_contrast = Float32(1.0)
    var vignette_strength = Float32(0.0)
    var sun_shadow_softness = Float32(0.005)

    var ec_opt = world.get_ptr[EnvironmentComponent](env_entity)
    if ec_opt:
        ref ec = ec_opt.value()[unsafe_offset=0]
        sun_dir = ec.sun_dir
        sun_radiance = ec.sun_radiance
        ibl_intensity = ec.ibl_intensity
        exposure = ec.exposure
        turbidity = ec.turbidity

    if rend_opt:
        ref ren = rend_opt.value()[unsafe_offset=0]
        sky_top_rgb = ren.sky_top_rgb
        sky_bottom_rgb = ren.sky_bottom_rgb
        cloud_coverage = ren.cloud_coverage
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            sun_dir = gpu.sun_dir
            sun_radiance = gpu.sun_radiance
            ibl_intensity = gpu.ibl_intensity
            exposure = gpu.exposure
            cloud_coverage = gpu.cloud_coverage
            star_intensity = gpu.star_intensity
            enable_aerial = gpu.enable_aerial_perspective
            sky_zenith_rgb = gpu.sky_zenith_clear
            sky_horizon_rgb = gpu.sky_horizon_clear
            var is_hdri_bg_active = hdri_active and hdri_show_background
            use_custom_sky_dome = not is_hdri_bg_active and (
                gpu.sky_zenith_clear.length_squared() > Float32(1e-6)
                or gpu.sky_horizon_clear.length_squared() > Float32(1e-6)
            )
            enable_froxel_fog = gpu.enable_froxel_fog
            fog_density = gpu.fog_density
            fog_height_falloff = gpu.fog_height_falloff
            fog_anisotropy_g = gpu.fog_anisotropy_g
            fog_base_height_y = gpu.fog_base_height_y
            fog_albedo = gpu.fog_albedo
            froxel_far_z = gpu.froxel_far_z
            enable_gpu_rain = gpu.enable_gpu_rain
            rain_intensity = gpu.rain_intensity
            weather_wetness = gpu.weather_wetness
            wind_velocity = gpu.wind_velocity
            bloom_intensity = gpu.bloom_intensity
            bloom_threshold = gpu.bloom_threshold
            glare_streak_strength = gpu.glare_streak_strength
            grade_saturation = gpu.grade_saturation
            grade_contrast = gpu.grade_contrast
            vignette_strength = gpu.camera_lens.vignette_strength
            sun_shadow_softness = gpu.sun_shadow_softness

    var s = String("{")
    s += '"has_override": true'
    s += ', "mood_name": ' + json_quote(mood_name)
    s += ', "sun_dir": ' + _stage_vec3_json(sun_dir, Vec3(0.46, 0.58, -0.67).normalized())
    s += ', "sun_radiance": ' + _stage_vec3_json(sun_radiance, Vec3(3.2, 3.0, 2.75))
    s += ', "ibl_intensity": ' + _stage_f32_json(ibl_intensity, Float32(1.0))
    s += ', "exposure": ' + _stage_f32_json(exposure, Float32(1.08))
    s += ', "turbidity": ' + _stage_f32_json(turbidity, Float32(1.2))
    s += ', "solar_intensity": ' + _stage_f32_json(solar_intensity, Float32(6.0))
    s += ', "aerial_km_per_unit": ' + _stage_f32_json(aerial_km_per_unit, Float32(0.005))
    s += ', "cloud_coverage": ' + _stage_f32_json(cloud_coverage, Float32(0.28))
    s += ', "star_intensity": ' + _stage_f32_json(star_intensity, Float32(0.0))
    s += ', "ground_albedo": ' + _stage_vec3_json(ground_albedo, Vec3(0.18, 0.16, 0.14))
    s += ', "enable_aerial": ' + ("true" if enable_aerial else "false")
    s += ', "use_custom_sky_dome": ' + ("true" if use_custom_sky_dome else "false")
    s += ', "sky_zenith_rgb": ' + _stage_vec3_json(sky_zenith_rgb)
    s += ', "sky_horizon_rgb": ' + _stage_vec3_json(sky_horizon_rgb)
    s += ', "sky_ground_rgb": ' + _stage_vec3_json(sky_ground_rgb, Vec3(0.02, 0.02, 0.03))
    s += ', "sky_sun_lobe_rgb": ' + _stage_vec3_json(sky_sun_lobe_rgb, Vec3(1.0, 1.0, 1.0))
    s += ', "sky_top_rgb": ' + String(UInt64(sky_top_rgb))
    s += ', "sky_bottom_rgb": ' + String(UInt64(sky_bottom_rgb))
    s += ', "enable_froxel_fog": ' + ("true" if enable_froxel_fog else "false")
    s += ', "fog_density": ' + _stage_f32_json(fog_density, Float32(0.008))
    s += ', "fog_height_falloff": ' + _stage_f32_json(fog_height_falloff, Float32(0.08))
    s += ', "fog_anisotropy_g": ' + _stage_f32_json(fog_anisotropy_g, Float32(0.72))
    s += ', "fog_base_height_y": ' + _stage_f32_json(fog_base_height_y, Float32(0.0))
    s += ', "fog_albedo": ' + _stage_vec3_json(fog_albedo, Vec3(0.88, 0.91, 0.96))
    s += ', "froxel_far_z": ' + _stage_f32_json(froxel_far_z, Float32(180.0))
    s += ', "enable_gpu_rain": ' + ("true" if enable_gpu_rain else "false")
    s += ', "rain_intensity": ' + _stage_f32_json(rain_intensity, Float32(0.0))
    s += ', "weather_wetness": ' + _stage_f32_json(weather_wetness, Float32(0.0))
    s += ', "wind_velocity": ' + _stage_vec3_json(wind_velocity)
    s += ', "bloom_intensity": ' + _stage_f32_json(bloom_intensity, Float32(0.08))
    s += ', "bloom_threshold": ' + _stage_f32_json(bloom_threshold, Float32(0.90))
    s += ', "glare_streak_strength": ' + _stage_f32_json(glare_streak_strength, Float32(0.0))
    s += ', "grade_saturation": ' + _stage_f32_json(grade_saturation, Float32(1.0))
    s += ', "grade_contrast": ' + _stage_f32_json(grade_contrast, Float32(1.0))
    s += ', "vignette_strength": ' + _stage_f32_json(vignette_strength, Float32(0.0))
    s += ', "sun_shadow_softness": ' + _stage_f32_json(sun_shadow_softness, Float32(0.005))
    s += "}"
    return s^


def export_flscn_impl(
    title: String,
    path: String,
    world: World,
    objects: StageObjects,
    cam: StageCamera,
    art_env_json: String,
) raises -> Bool:
    """Serializes `Stage3D` ECS world, entity names, mood/atmosphere (`art_env`), and camera (`art_camera`) into `.flscn`."""
    if path.byte_length() == 0:
        return False
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)

    var reg = ComponentRegistry.with_builtins()
    register_render_codecs(reg)
    var scene = Scene(title)
    var base_bytes = scene.save_flscn_bytes(world, reg)
    var doc = parse_json(base_bytes)
    if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
        return False

    var slot_entities = List[Entity]()
    for idx in range(len(world.entities)):
        if world.entities[idx].alive:
            slot_entities.append(Entity(UInt32(idx), world.entities[idx].generation))

    ref root_node = doc.nodes[doc.root]
    var out = String("{\n")
    var wrote = 0
    for i in range(len(root_node.keys)):
        var k = root_node.keys[i]
        if k == "art_env" or k == "art_camera":
            continue
        if wrote > 0:
            out += ",\n"
        if k == "entities":
            var arr = root_node.children[i]
            out += '  "entities": ['
            var n_ents = doc.array_size(arr)
            for ei in range(n_ents):
                var item = doc.at(arr, ei)
                var slot_id = doc.integer(doc.object_get(item, "slot"), ei)
                var parent_id = doc.integer(doc.object_get(item, "parent"), -1)
                var comps_node = doc.object_get(item, "components")
                ref comps = doc.nodes[comps_node]
                var has_meta = False
                for ci in range(len(comps.keys)):
                    if comps.keys[ci] == "StudioEntityMetaComponent":
                        has_meta = True
                        break
                var inject_name = String()
                var inject_vis = True
                if not has_meta and ei < len(slot_entities):
                    var ent = slot_entities[ei]
                    var h = objects.handles_by_entity.get(ent.to_bits(), -1)
                    if h >= 0:
                        inject_name = objects.names.get(h, String())
                        if inject_name.byte_length() == 0:
                            inject_name = "StageObject_" + String(h)
                        inject_vis = objects.visible(world, ent)
                out += (
                    '\n    {"slot": '
                    + String(slot_id)
                    + ', "parent": '
                    + String(parent_id)
                    + ', "components": {'
                )
                var cw = 0
                for ci in range(len(comps.keys)):
                    if cw > 0:
                        out += ","
                    out += "\n      " + json_quote(comps.keys[ci]) + ": " + json_text(doc, comps.children[ci])
                    cw += 1
                if inject_name.byte_length() > 0:
                    if cw > 0:
                        out += ","
                    out += (
                        '\n      "StudioEntityMetaComponent": '
                        + _stage_entity_meta_json(inject_name, inject_vis)
                    )
                out += "\n    }}"
                if ei + 1 < n_ents:
                    out += ","
            out += "\n  ]"
        else:
            out += "  " + json_quote(k) + ": " + json_text(doc, root_node.children[i])
        wrote += 1

    var art_cam = (
        '{"eye": '
        + _stage_vec3_json(cam.eye, Vec3(-6.5, 4.2, -9.5))
        + ', "target": '
        + _stage_vec3_json(cam.target, Vec3(0.0, 0.9, 1.0))
        + ', "fov_deg": '
        + _stage_f32_json(cam.fov_deg, Float32(55.0))
        + "}"
    )
    if wrote > 0:
        out += ",\n"
    out += '  "art_env": ' + art_env_json
    out += ',\n  "art_camera": ' + art_cam + "\n}\n"

    var out_bytes = List[UInt8](out.as_bytes())
    var probe = parse_json(out_bytes)
    if not probe.valid or probe.root < 0 or probe.nodes[probe.root].kind != 5:
        return False
    return write_file_durable(path, out_bytes)
