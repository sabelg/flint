"""Curated Lighting, Atmosphere & Post-FX Mood Presets for `Stage3D` (`flint.sketch.stage_moods`).

Extracted from `flint.sketch.stage` to keep the stage facade modular. Provides:
- `apply_env_and_sun`: updates `EnvironmentComponent`, `RenderWorld`, Vulkan GPU slot, and cached sun angles
- `apply_sun_angles`: sets sun azimuth/elevation + HDR radiance
- `apply_sun_direction_only`: rotates the sun while keeping the active mood's radiance/IBL/exposure
- `apply_mood_preset`: applies any of the 6 curated atmosphere presets (`golden_hour`,
  `overcast_studio`, `neon_rain`, `moonlit_fog`, `stylized_meadow`, `void_gallery`)
"""
from std.math import isfinite, max, min, sqrt
from flint.app import Resources
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.core.math import Vec3
from flint.ecs.world import Entity, World
from flint.render.aaa_ibl import BakedIblEnvironment, SkyDomeParams, bake_bc6h_ibl_cubemap_and_sh9
from flint.render.aaa_sky_atmosphere import BrunetonAtmosphereParams
from flint.render.plugin import EnvironmentComponent
from flint.render.render_world import RenderWorld, ScalableRenderer

comptime _DEG_TO_RAD: Float32 = 0.017453292519943295
comptime _RAD_TO_DEG: Float32 = 57.29577951308232


@always_inline
def _finite_f32(v: Float32, fallback: Float32) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _is_finite_v3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _finite_nonneg_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        max(Float32(0.0), v.x) if isfinite(v.x) else fallback.x,
        max(Float32(0.0), v.y) if isfinite(v.y) else fallback.y,
        max(Float32(0.0), v.z) if isfinite(v.z) else fallback.z,
    )


@always_inline
def _safe_dir_v3(v: Vec3, fallback: Vec3) -> Vec3:
    if not _is_finite_v3(v):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 <= Float32(1e-8):
        return fallback
    var d = v.normalized()
    return d if _is_finite_v3(d) else fallback


def normalize_mood_name(preset: String) -> String:
    """Normalizes a preset name to one of the 6 supported stage moods (defaulting to `golden_hour`)."""
    var key = preset.lower()
    if (
        key == "golden_hour"
        or key == "overcast_studio"
        or key == "neon_rain"
        or key == "moonlit_fog"
        or key == "stylized_meadow"
        or key == "void_gallery"
    ):
        return key^
    return String("golden_hour")


def apply_env_and_sun(
    mut world: World,
    mut resources: Resources,
    env_entity: Entity,
    mut cam_exposure: Float32,
    mut sun_az_deg: Float32,
    mut sun_el_deg: Float32,
    sun_dir: Vec3,
    sun_rad: Vec3,
    ibl_intensity: Float32,
    exposure: Float32,
    turbidity: Float32,
):
    """Propagates sanitized sun/IBL/exposure parameters to ECS `EnvironmentComponent`, `RenderWorld`, and Vulkan GPU."""
    var sdir = _safe_dir_v3(sun_dir, Vec3(0.38, 0.80, -0.46).normalized())
    var srad = _finite_nonneg_v3(sun_rad, Vec3(1.0, 0.96, 0.88) * Float32(3.2))
    var safe_ibl = max(Float32(0.0), ibl_intensity) if isfinite(ibl_intensity) else Float32(1.0)
    var safe_exp = max(Float32(0.05), min(Float32(16.0), exposure)) if isfinite(exposure) else Float32(1.0)
    var safe_turb = max(Float32(0.5), min(Float32(20.0), turbidity)) if isfinite(turbidity) else Float32(1.35)
    var az_deg = det_atan2(sdir.x, sdir.z) * _RAD_TO_DEG
    if az_deg < Float32(0.0):
        az_deg += Float32(360.0)
    var horiz = sqrt(max(Float32(1e-8), sdir.x * sdir.x + sdir.z * sdir.z))
    var el_deg = det_atan2(sdir.y, horiz) * _RAD_TO_DEG
    cam_exposure = safe_exp
    sun_az_deg = az_deg
    sun_el_deg = el_deg
    if not env_entity.is_null() and world.is_alive(env_entity):
        var ec_opt = world.get_ptr_mut[EnvironmentComponent](env_entity)
        if ec_opt:
            ref ec = ec_opt.value()[unsafe_offset=0]
            ec.sun_dir = sdir
            ec.sun_radiance = srad
            ec.ibl_intensity = safe_ibl
            ec.exposure = safe_exp
            ec.turbidity = safe_turb
            ec.enabled = True
    var rw_opt = resources.get_ptr_mut[RenderWorld]()
    if rw_opt:
        ref rw = rw_opt.value()[unsafe_offset=0]
        rw.sun_dir = sdir
        rw.sun_radiance = srad
        rw.ibl_intensity = safe_ibl
        rw.camera.exposure = safe_exp
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
        ref gpu = rend_opt.value()[unsafe_offset=0].gpu_slot[0]
        gpu.sun_dir = sdir
        gpu.sun_radiance = srad
        gpu.ibl_intensity = safe_ibl
        gpu.exposure = safe_exp


def apply_sun_angles(
    mut world: World,
    mut resources: Resources,
    env_entity: Entity,
    mut cam_exposure: Float32,
    mut sun_az_deg: Float32,
    mut sun_el_deg: Float32,
    azimuth_deg: Float32,
    elevation_deg: Float32,
    color: Vec3,
    intensity: Float32,
):
    """Sets the directional sun angle (`azimuth_deg`, `elevation_deg`) and HDR radiance."""
    var cur_az = sun_az_deg if isfinite(sun_az_deg) else Float32(38.0)
    var cur_el = sun_el_deg if isfinite(sun_el_deg) else Float32(22.0)
    var ibl = Float32(1.0)
    var exp = Float32(1.0)
    var turb = Float32(1.35)
    var ec_opt = world.get_ptr[EnvironmentComponent](env_entity)
    if ec_opt:
        ibl = ec_opt.value()[unsafe_offset=0].ibl_intensity
        exp = ec_opt.value()[unsafe_offset=0].exposure
        turb = ec_opt.value()[unsafe_offset=0].turbidity
    var safe_az = _finite_f32(azimuth_deg, cur_az)
    var safe_el = _finite_f32(elevation_deg, cur_el)
    var az = safe_az * _DEG_TO_RAD
    var el = safe_el * _DEG_TO_RAD
    var cos_el = det_cos(el)
    var sin_el = det_sin(el)
    var sdir = _safe_dir_v3(
        Vec3(det_sin(az) * cos_el, sin_el, det_cos(az) * cos_el),
        Vec3(0.38, 0.80, -0.46).normalized(),
    )
    var safe_col = _finite_nonneg_v3(color, Vec3(1.0, 0.96, 0.88))
    var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(3.2)
    var srad = _finite_nonneg_v3(safe_col * safe_int, Vec3(1.0, 0.96, 0.88) * Float32(3.2))
    apply_env_and_sun(
        world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg, sdir, srad, ibl, exp, turb
    )


def apply_sun_direction_only(
    mut world: World,
    mut resources: Resources,
    env_entity: Entity,
    mut cam_exposure: Float32,
    mut sun_az_deg: Float32,
    mut sun_el_deg: Float32,
    azimuth_deg: Float32,
    elevation_deg: Float32,
):
    """Updates only the sun direction while preserving active mood sun color, intensity, IBL, and exposure."""
    var cur_az = sun_az_deg if isfinite(sun_az_deg) else Float32(38.0)
    var cur_el = sun_el_deg if isfinite(sun_el_deg) else Float32(22.0)
    var srad = Vec3(1.0, 0.96, 0.88) * Float32(3.2)
    var ibl = Float32(1.0)
    var exp = Float32(1.0)
    var turb = Float32(1.35)
    var ec_opt = world.get_ptr[EnvironmentComponent](env_entity)
    if ec_opt:
        ref ec = ec_opt.value()[unsafe_offset=0]
        srad = ec.sun_radiance
        ibl = ec.ibl_intensity
        exp = ec.exposure
        turb = ec.turbidity
    var safe_az = _finite_f32(azimuth_deg, cur_az)
    var safe_el = _finite_f32(elevation_deg, cur_el)
    var az = safe_az * _DEG_TO_RAD
    var el = safe_el * _DEG_TO_RAD
    var cos_el = det_cos(el)
    var sin_el = det_sin(el)
    var sdir = _safe_dir_v3(
        Vec3(det_sin(az) * cos_el, sin_el, det_cos(az) * cos_el),
        Vec3(0.38, 0.80, -0.46).normalized(),
    )
    apply_env_and_sun(
        world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg, sdir, srad, ibl, exp, turb
    )


def apply_mood_preset(
    mut world: World,
    mut resources: Resources,
    env_entity: Entity,
    environment_probe: BakedIblEnvironment,
    has_authored_probe: Bool,
    mut active_mood: String,
    mut cam_exposure: Float32,
    mut sun_az_deg: Float32,
    mut sun_el_deg: Float32,
    preset: String,
):
    """Applies one of 6 curated lighting/atmosphere/post-FX mood presets:
    `golden_hour`, `overcast_studio`, `neon_rain`, `moonlit_fog`, `stylized_meadow`, `void_gallery`."""
    var eff = normalize_mood_name(preset)
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if not rend_opt:
        return
    active_mood = eff
    ref ren = rend_opt.value()[unsafe_offset=0]

    if eff == "overcast_studio":
        var sdir = Vec3(0.28, 0.88, -0.38).normalized()
        var atmo = BrunetonAtmosphereParams(
            sun_dir=sdir,
            turbidity=Float32(2.2),
            solar_intensity=Float32(2.4),
            aerial_km_per_unit=Float32(0.004),
            cloud_coverage=Float32(0.88),
            star_intensity=Float32(0.0),
        )
        atmo.ground_albedo = Vec3(0.22, 0.22, 0.23)
        ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
        ren.sky_top_rgb = 0x7A8794
        ren.sky_bottom_rgb = 0xBAC4CE
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            gpu.enable_froxel_fog = True
            gpu.fog_density = Float32(0.004)
            gpu.fog_height_falloff = Float32(0.04)
            gpu.fog_anisotropy_g = Float32(0.35)
            gpu.fog_base_height_y = Float32(0.0)
            gpu.fog_albedo = Vec3(0.76, 0.80, 0.85)
            gpu.froxel_far_z = Float32(140.0)
            gpu.enable_gpu_rain = False
            gpu.rain_intensity = Float32(0.0)
            gpu.weather_wetness = Float32(0.0)
            gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
            gpu.bloom_intensity = Float32(0.04)
            gpu.bloom_threshold = Float32(1.10)
            gpu.glare_streak_strength = Float32(0.0)
            gpu.grade_saturation = Float32(0.95)
            gpu.grade_contrast = Float32(0.98)
            gpu.camera_lens.vignette_strength = Float32(0.08)
            gpu.sun_shadow_softness = Float32(0.045)
        apply_env_and_sun(
            world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg,
            sdir, Vec3(1.35, 1.38, 1.42), Float32(1.35), Float32(1.00), Float32(2.2),
        )

    elif eff == "neon_rain":
        var sdir = Vec3(-0.32, 0.35, -0.88).normalized()
        var atmo = BrunetonAtmosphereParams(
            sun_dir=Vec3(-0.32, -0.15, 0.94).normalized(),
            turbidity=Float32(1.6),
            solar_intensity=Float32(0.45),
            aerial_km_per_unit=Float32(0.005),
            cloud_coverage=Float32(0.55),
            star_intensity=Float32(0.0),
        )
        atmo.ground_albedo = Vec3(0.02, 0.02, 0.03)
        ren.set_bruneton_atmosphere(atmo, enable_aerial=False)
        ren.sky_top_rgb = 0x0B1024
        ren.sky_bottom_rgb = 0x221638
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            var dome = SkyDomeParams()
            dome.zenith_rgb = Vec3(0.025, 0.035, 0.085)
            dome.horizon_rgb = Vec3(0.08, 0.055, 0.14)
            dome.ground_rgb = Vec3(0.02, 0.02, 0.03)
            dome.sun_dir = sdir
            dome.sun_lobe_rgb = Vec3(0.4, 0.5, 0.9)
            if not has_authored_probe:
                var ibl = bake_bc6h_ibl_cubemap_and_sh9(
                    dome, base_dim=gpu.env_cube_dim, mip_levels=gpu.env_mip_levels
                )
                gpu.upload_ibl_environment(ibl)
            gpu.cloud_coverage = Float32(0.55)
            gpu.star_intensity = Float32(0.0)
            gpu.enable_aerial_perspective = False
            gpu.sky_zenith_clear = Vec3(0.025, 0.035, 0.085)
            gpu.sky_horizon_clear = Vec3(0.09, 0.06, 0.16)
            gpu.enable_froxel_fog = True
            gpu.fog_density = Float32(0.014)
            gpu.fog_height_falloff = Float32(0.09)
            gpu.fog_anisotropy_g = Float32(0.68)
            gpu.fog_base_height_y = Float32(0.0)
            gpu.fog_albedo = Vec3(0.22, 0.28, 0.42)
            gpu.froxel_far_z = Float32(120.0)
            gpu.enable_gpu_rain = True
            gpu.rain_intensity = Float32(0.85)
            gpu.weather_wetness = Float32(0.92)
            gpu.wind_velocity = Vec3(1.8, -0.6, 0.9)
            gpu.bloom_intensity = Float32(0.28)
            gpu.bloom_threshold = Float32(0.65)
            gpu.glare_streak_strength = Float32(0.22)
            gpu.grade_saturation = Float32(1.18)
            gpu.grade_contrast = Float32(1.12)
            gpu.camera_lens.vignette_strength = Float32(0.28)
            gpu.sun_shadow_softness = Float32(0.020)
        apply_env_and_sun(
            world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg,
            sdir, Vec3(0.28, 0.38, 0.68), Float32(0.48), Float32(1.18), Float32(1.6),
        )

    elif eff == "moonlit_fog":
        var moon_dir = Vec3(-0.28, 0.44, -0.85).normalized()
        var atmo = BrunetonAtmosphereParams(
            sun_dir=Vec3(-0.28, -0.15, 0.95).normalized(),
            turbidity=Float32(1.10),
            solar_intensity=Float32(0.85),
            aerial_km_per_unit=Float32(0.006),
            cloud_coverage=Float32(0.22),
            star_intensity=Float32(1.25),
        )
        atmo.ground_albedo = Vec3(0.04, 0.05, 0.08)
        ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
        ren.sky_top_rgb = 0x081126
        ren.sky_bottom_rgb = 0x1D2E4D
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            gpu.sky_zenith_clear = Vec3(0.012, 0.020, 0.055)
            gpu.sky_horizon_clear = Vec3(0.045, 0.065, 0.125)
            gpu.enable_froxel_fog = True
            gpu.fog_density = Float32(0.022)
            gpu.fog_height_falloff = Float32(0.14)
            gpu.fog_anisotropy_g = Float32(0.76)
            gpu.fog_base_height_y = Float32(0.0)
            gpu.fog_albedo = Vec3(0.42, 0.54, 0.78)
            gpu.froxel_far_z = Float32(110.0)
            gpu.enable_gpu_rain = False
            gpu.rain_intensity = Float32(0.0)
            gpu.weather_wetness = Float32(0.15)
            gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
            gpu.bloom_intensity = Float32(0.16)
            gpu.bloom_threshold = Float32(0.75)
            gpu.glare_streak_strength = Float32(0.06)
            gpu.grade_saturation = Float32(0.88)
            gpu.grade_contrast = Float32(1.08)
            gpu.camera_lens.vignette_strength = Float32(0.26)
            gpu.sun_shadow_softness = Float32(0.015)
        apply_env_and_sun(
            world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg,
            moon_dir, Vec3(0.42, 0.55, 0.92), Float32(0.42), Float32(1.22), Float32(1.10),
        )

    elif eff == "stylized_meadow":
        var sdir = Vec3(0.38, 0.76, 0.52).normalized()
        var atmo = BrunetonAtmosphereParams(
            sun_dir=sdir,
            turbidity=Float32(0.85),
            solar_intensity=Float32(6.2),
            aerial_km_per_unit=Float32(0.0035),
            cloud_coverage=Float32(0.42),
            star_intensity=Float32(0.0),
        )
        atmo.ground_albedo = Vec3(0.16, 0.24, 0.12)
        ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
        ren.sky_top_rgb = 0x3478C6
        ren.sky_bottom_rgb = 0xA8D4F5
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            gpu.enable_froxel_fog = True
            gpu.fog_density = Float32(0.0025)
            gpu.fog_height_falloff = Float32(0.05)
            gpu.fog_anisotropy_g = Float32(0.65)
            gpu.fog_base_height_y = Float32(0.0)
            gpu.fog_albedo = Vec3(0.75, 0.88, 1.0)
            gpu.froxel_far_z = Float32(220.0)
            gpu.enable_gpu_rain = False
            gpu.rain_intensity = Float32(0.0)
            gpu.weather_wetness = Float32(0.0)
            gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
            gpu.bloom_intensity = Float32(0.08)
            gpu.bloom_threshold = Float32(0.95)
            gpu.glare_streak_strength = Float32(0.0)
            gpu.grade_saturation = Float32(1.20)
            gpu.grade_contrast = Float32(1.04)
            gpu.camera_lens.vignette_strength = Float32(0.10)
            gpu.sun_shadow_softness = Float32(0.008)
        apply_env_and_sun(
            world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg,
            sdir, Vec3(3.8, 3.65, 3.35), Float32(1.18), Float32(1.02), Float32(0.85),
        )

    elif eff == "void_gallery":
        var sdir = Vec3(0.42, 0.74, -0.52).normalized()
        ren.sky_top_rgb = 0x14161B
        ren.sky_bottom_rgb = 0x22262E
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            var dome = SkyDomeParams()
            dome.zenith_rgb = Vec3(0.035, 0.038, 0.045)
            dome.horizon_rgb = Vec3(0.065, 0.070, 0.082)
            dome.ground_rgb = Vec3(0.025, 0.025, 0.028)
            dome.sun_dir = sdir
            dome.sun_lobe_rgb = Vec3(1.8, 1.75, 1.65)
            if not has_authored_probe:
                var ibl = bake_bc6h_ibl_cubemap_and_sh9(
                    dome, base_dim=gpu.env_cube_dim, mip_levels=gpu.env_mip_levels
                )
                gpu.upload_ibl_environment(ibl)
            gpu.cloud_coverage = Float32(0.0)
            gpu.star_intensity = Float32(0.0)
            gpu.enable_aerial_perspective = False
            gpu.sky_zenith_clear = dome.zenith_rgb
            gpu.sky_horizon_clear = dome.horizon_rgb
            gpu.enable_froxel_fog = False
            gpu.fog_density = Float32(0.0)
            gpu.enable_gpu_rain = False
            gpu.rain_intensity = Float32(0.0)
            gpu.weather_wetness = Float32(0.0)
            gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
            gpu.bloom_intensity = Float32(0.05)
            gpu.bloom_threshold = Float32(1.05)
            gpu.glare_streak_strength = Float32(0.0)
            gpu.grade_saturation = Float32(1.00)
            gpu.grade_contrast = Float32(1.05)
            gpu.camera_lens.vignette_strength = Float32(0.22)
            gpu.sun_shadow_softness = Float32(0.010)
        apply_env_and_sun(
            world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg,
            sdir, Vec3(2.8, 2.75, 2.65), Float32(0.62), Float32(1.00), Float32(1.0),
        )

    else:
        # golden_hour (default)
        var sdir = Vec3(0.45, 0.22, 0.87).normalized()
        var atmo = BrunetonAtmosphereParams(
            sun_dir=sdir,
            turbidity=Float32(1.35),
            solar_intensity=Float32(7.5),
            aerial_km_per_unit=Float32(0.008),
            cloud_coverage=Float32(0.35),
            star_intensity=Float32(0.0),
        )
        atmo.ground_albedo = Vec3(0.20, 0.14, 0.09)
        ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
        ren.sky_top_rgb = 0x2B4878
        ren.sky_bottom_rgb = 0xF29F58
        if ren.uses_vulkan():
            ref gpu = ren.gpu_slot[0]
            gpu.enable_froxel_fog = True
            gpu.fog_density = Float32(0.0022)
            gpu.fog_height_falloff = Float32(0.12)
            gpu.fog_anisotropy_g = Float32(0.78)
            gpu.fog_base_height_y = Float32(-0.5)
            gpu.fog_albedo = Vec3(1.0, 0.78, 0.55)
            gpu.froxel_far_z = Float32(180.0)
            gpu.enable_gpu_rain = False
            gpu.rain_intensity = Float32(0.0)
            gpu.weather_wetness = Float32(0.0)
            gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
            gpu.bloom_intensity = Float32(0.14)
            gpu.bloom_threshold = Float32(0.85)
            gpu.glare_streak_strength = Float32(0.08)
            gpu.grade_saturation = Float32(1.10)
            gpu.grade_contrast = Float32(1.06)
            gpu.camera_lens.vignette_strength = Float32(0.18)
            gpu.sun_shadow_softness = Float32(0.012)
        apply_env_and_sun(
            world, resources, env_entity, cam_exposure, sun_az_deg, sun_el_deg,
            sdir, Vec3(4.8, 2.55, 0.95), Float32(1.10), Float32(1.05), Float32(1.35),
        )

    if has_authored_probe and ren.uses_vulkan():
        ren.gpu_slot[0].upload_ibl_environment(environment_probe)
