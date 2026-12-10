"""High-Altitude Sunset Cumulus Cloudscape & Twilight Waterfront City Renderer (`flint.render.sunset_clouds`).

100% Pure Mojo 1.2:
  - Procedural sunset twilight sky + high-altitude cumulus cloud deck lit from below in
    fiery orange, amber, crimson, and magenta against cool dusk-blue zenith (`eval_sunset_sky_and_clouds`).
  - Ready-to-compile Vulkan GLSL sunset cloud sky shader (`export_sunset_clouds_glsl`).
  - End-to-end twilight waterfront city renderer (`render_twilight_city_frame`,
    `render_twilight_city_flyover`): renders extruded GIS skyline + glowing windows + Ferris wheel
    + rooftop red aviation beacons + rippled reflective bay water + directional water-skim motion
    blur into `.png`, `.gif`, and `.y4m`.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt, tan

from flint.assets.city_gis import CityDataset
from flint.assets.image import encode_png
from flint.camera.spline_sequencer import (
    DroneCameraState,
    DroneSplinePath,
    apply_velocity_motion_blur,
    evaluate_drone_spline,
)
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.urban_twilight import (
    TwilightFacadeConfig,
    bake_twilight_facade_atlas,
    build_ferris_wheel_mesh,
    extrude_city_buildings_mesh,
)
from flint.sketch.stage_capture import write_animated_gif
from flint.studio.video_render import write_y4m_video


@fieldwise_init
struct SunsetSkyConfig(Copyable, ImplicitlyCopyable, Movable):
    var sun_azimuth_deg: Float32
    var sun_elev_deg: Float32
    var cloud_coverage: Float32
    var cloud_altitude_m: Float32
    var time_sec: Float32

    @staticmethod
    def yokohama_dusk() -> Self:
        return Self(Float32(-14.0), Float32(2.5), Float32(0.56), Float32(2400.0), Float32(0.0))


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(max(0, min(255, a))) << 24)
        | (UInt32(max(0, min(255, r))) << 16)
        | (UInt32(max(0, min(255, g))) << 8)
        | UInt32(max(0, min(255, b)))
    )


@always_inline
def _hash01(ix: Int, iz: Int) -> Float32:
    var h = (UInt32(ix) * UInt32(0x8DA6B343)) ^ (UInt32(iz) * UInt32(0xD8163841))
    h ^= h >> 13
    h *= UInt32(0x5BD1E995)
    h ^= h >> 15
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


def _vnoise2(x: Float32, z: Float32) -> Float32:
    var ix = Int(floor(x))
    var iz = Int(floor(z))
    var fx = x - Float32(ix)
    var fz = z - Float32(iz)
    var ux = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
    var uz = fz * fz * (Float32(3.0) - Float32(2.0) * fz)
    var a = _hash01(ix, iz)
    var b = _hash01(ix + 1, iz)
    var c = _hash01(ix, iz + 1)
    var d = _hash01(ix + 1, iz + 1)
    return (a + (b - a) * ux) * (Float32(1.0) - uz) + (c + (d - c) * ux) * uz


def _cloud_fbm(x: Float32, z: Float32) -> Float32:
    var s = Float32(0.0)
    var amp = Float32(0.54)
    var freq = Float32(1.0)
    for _ in range(4):
        s += _vnoise2(x * freq, z * freq) * amp
        freq *= Float32(2.07)
        amp *= Float32(0.5)
    return s


def eval_sunset_sky_and_clouds(ray_dir_in: Vec3, cfg: SunsetSkyConfig) -> Vec3:
    """Evaluates physical-inspired golden-hour sunset gradient + bottom-lit cumulus cloud deck `[0, 1]`."""
    var rl = max(Float32(1e-6), sqrt(ray_dir_in.x * ray_dir_in.x + ray_dir_in.y * ray_dir_in.y + ray_dir_in.z * ray_dir_in.z))
    var d = Vec3(ray_dir_in.x / rl, ray_dir_in.y / rl, ray_dir_in.z / rl)
    var y = max(Float32(0.0), d.y)

    var az = cfg.sun_azimuth_deg * Float32(0.0174532925)
    var el = cfg.sun_elev_deg * Float32(0.0174532925)
    var sun_dir = Vec3(sin(az) * cos(el), sin(el), -cos(az) * cos(el))
    var sun_dot = max(Float32(0.0), d.x * sun_dir.x + d.y * sun_dir.y + d.z * sun_dir.z)

    # Twilight vertical gradient: fiery amber horizon -> magenta mid-sky -> deep cobalt zenith
    var t_low = _clamp01(y * Float32(4.2))
    var t_hi = _clamp01((y - Float32(0.18)) * Float32(2.2))
    var col_hor = Vec3(1.00, 0.54, 0.24)
    var col_mid = Vec3(0.52, 0.34, 0.56)
    var col_zen = Vec3(0.11, 0.17, 0.34)
    var sky = col_hor * (Float32(1.0) - t_low) + col_mid * t_low
    sky = sky * (Float32(1.0) - t_hi) + col_zen * t_hi

    # Mie forward-scattering golden sun halo
    var halo = sun_dot * sun_dot * sun_dot * sun_dot
    sky = sky + Vec3(0.55, 0.26, 0.08) * halo

    # High-altitude cumulus cloud plane intersection
    if d.y > Float32(0.018):
        var t_plane = cfg.cloud_altitude_m / d.y
        var px = d.x * t_plane * Float32(0.00028) + cfg.time_sec * Float32(0.015)
        var pz = d.z * t_plane * Float32(0.00028)
        var n = _cloud_fbm(px, pz)
        var density = _clamp01((n - (Float32(1.0) - cfg.cloud_coverage)) * Float32(2.8))
        var horizon_fade = _clamp01((d.y - Float32(0.018)) * Float32(9.0))
        density *= horizon_fade
        if density > Float32(0.005):
            # Bottom-lit sunset cumulus: glowing coral/crimson near sun, slate-violet shaded tops
            var edge_lit = _clamp01(Float32(1.0) - density * Float32(0.75)) * (Float32(0.35) + Float32(0.65) * sun_dot)
            var cloud_dark = Vec3(0.22, 0.19, 0.30)
            var cloud_fire = Vec3(0.98, 0.42, 0.32)
            var cloud_gold = Vec3(1.00, 0.72, 0.40)
            var c_col = cloud_dark * (Float32(1.0) - edge_lit) + cloud_fire * edge_lit + cloud_gold * (edge_lit * halo * Float32(0.9))
            sky = sky * (Float32(1.0) - density * Float32(0.88)) + c_col * (density * Float32(0.88))

    return Vec3(_clamp01(sky.x), _clamp01(sky.y), _clamp01(sky.z))


def export_sunset_clouds_glsl() -> String:
    """Exports a Vulkan GLSL sunset cumulus cloud sky shader for Flint's atmosphere pipeline."""
    return (
        "#version 460\n"
        "// Flint Engine v5 High-Altitude Sunset Cumulus Cloud Sky Pass\n"
        "float flintHash21(vec2 p) {\n"
        "    p = fract(p * vec2(123.34, 456.21));\n"
        "    p += dot(p, p + 45.32);\n"
        "    return fract(p.x * p.y);\n"
        "}\n"
        "float flintCloudFbm(vec2 p) {\n"
        "    float s = 0.0, a = 0.54;\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        vec2 i0 = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);\n"
        "        float n = mix(mix(flintHash21(i0), flintHash21(i0+vec2(1,0)), f.x),\n"
        "                      mix(flintHash21(i0+vec2(0,1)), flintHash21(i0+vec2(1,1)), f.x), f.y);\n"
        "        s += n * a; p *= 2.07; a *= 0.5;\n"
        "    }\n"
        "    return s;\n"
        "}\n"
        "vec3 evalFlintSunsetClouds(vec3 rayDir, vec3 sunDir, float coverage, float timeSec) {\n"
        "    vec3 d = normalize(rayDir); float y = max(0.0, d.y);\n"
        "    vec3 sky = mix(vec3(1.0, 0.54, 0.24), vec3(0.52, 0.34, 0.56), clamp(y * 4.2, 0.0, 1.0));\n"
        "    sky = mix(sky, vec3(0.11, 0.17, 0.34), clamp((y - 0.18) * 2.2, 0.0, 1.0));\n"
        "    float sd = max(0.0, dot(d, normalize(sunDir))); float halo = pow(sd, 4.0);\n"
        "    sky += vec3(0.55, 0.26, 0.08) * halo;\n"
        "    if (d.y > 0.018) {\n"
        "        vec2 uv = d.xz * (2400.0 / d.y) * 0.00028 + vec2(timeSec * 0.015, 0.0);\n"
        "        float den = clamp((flintCloudFbm(uv) - (1.0 - coverage)) * 2.8, 0.0, 1.0) * clamp((d.y - 0.018) * 9.0, 0.0, 1.0);\n"
        "        float lit = clamp(1.0 - den * 0.75, 0.0, 1.0) * (0.35 + 0.65 * sd);\n"
        "        vec3 cCol = mix(vec3(0.22, 0.19, 0.30), vec3(0.98, 0.42, 0.32), lit) + vec3(1.0, 0.72, 0.40) * lit * halo * 0.9;\n"
        "        sky = mix(sky, cCol, den * 0.88);\n"
        "    }\n"
        "    return clamp(sky, 0.0, 1.0);\n"
        "}\n"
    )


# ---------------------------------------------------------------------------
# End-to-End Twilight Waterfront City Software Renderer
# ---------------------------------------------------------------------------


def _project_point(p: Vec3, cam: DroneCameraState, w: Int, h: Int, focal: Float32) -> Tuple[Bool, Float32, Float32, Float32]:
    var rel = p - cam.pos
    var z = rel.x * cam.forward.x + rel.y * cam.forward.y + rel.z * cam.forward.z
    if z <= Float32(1.0):
        return (False, Float32(0.0), Float32(0.0), z)
    var x = rel.x * cam.right.x + rel.y * cam.right.y + rel.z * cam.right.z
    var y = rel.x * cam.up.x + rel.y * cam.up.y + rel.z * cam.up.z
    var sx = Float32(w) * Float32(0.5) + (x * focal) / z
    var sy = Float32(h) * Float32(0.5) - (y * focal) / z
    return (True, sx, sy, z)


def render_twilight_city_frame(
    dataset: CityDataset,
    cam: DroneCameraState,
    width: Int = 320,
    height: Int = 180,
    sky_cfg: SunsetSkyConfig = SunsetSkyConfig.yokohama_dusk(),
    enable_motion_blur: Bool = True,
) -> List[UInt32]:
    """Renders a twilight waterfront city frame: sunset clouds, lit skyline, Ferris wheel, rippled bay water & motion blur."""
    var w = max(64, width)
    var h = max(48, height)
    var pixels = List[UInt32](length=w * h, fill=_pack_argb(255, 18, 20, 32))
    var zbuf = List[Float32](length=w * h, fill=Float32(1.0e9))
    var fov_rad = cam.fov_deg * Float32(0.0174532925)
    var focal = Float32(h) / max(Float32(0.2), Float32(2.0) * tan(fov_rad * Float32(0.5)))

    # 1. Sunset cumulus cloud sky backdrop (and water plane horizon mask)
    var horizon_y = h // 2
    for y in range(h):
        var ndc_y = (Float32(h) * Float32(0.5) - Float32(y)) / focal
        for x in range(w):
            var ndc_x = (Float32(x) - Float32(w) * Float32(0.5)) / focal
            var rd = cam.forward + cam.right * ndc_x + cam.up * ndc_y
            if rd.y >= Float32(0.0):
                var sc = eval_sunset_sky_and_clouds(rd, sky_cfg)
                pixels[y * w + x] = _pack_argb(255, Int(sc.x * Float32(255.0)), Int(sc.y * Float32(255.0)), Int(sc.z * Float32(255.0)))
            else:
                if y < horizon_y:
                    horizon_y = y
                # Base deep twilight bay water with reflected sunset sky
                var refl_d = Vec3(rd.x, abs(rd.y) * Float32(0.85), rd.z)
                var rc = eval_sunset_sky_and_clouds(refl_d, sky_cfg)
                var fresnel = Float32(0.28) + Float32(0.52) * _clamp01(Float32(1.0) - abs(rd.y) * Float32(3.0))
                var w_r = Float32(0.04) * (Float32(1.0) - fresnel) + rc.x * fresnel
                var w_g = Float32(0.06) * (Float32(1.0) - fresnel) + rc.y * fresnel
                var w_b = Float32(0.11) * (Float32(1.0) - fresnel) + rc.z * fresnel
                pixels[y * w + x] = _pack_argb(255, Int(w_r * Float32(255.0)), Int(w_g * Float32(255.0)), Int(w_b * Float32(255.0)))

    # 2. Extrude city + Ferris wheel and rasterize with procedural twilight lit windows
    var built = extrude_city_buildings_mesh(dataset, 320)
    ref city_mesh = built[0]
    ref beacons = built[1]
    var facade = bake_twilight_facade_atlas(128, 128, TwilightFacadeConfig.default_cfg())
    ref emi_tex = facade[1]

    var nv = len(city_mesh.positions) // 3
    var nt = len(city_mesh.indices) // 3
    var sx = List[Float32](capacity=nv)
    var sy = List[Float32](capacity=nv)
    var sz = List[Float32](capacity=nv)
    var ok_v = List[Bool](capacity=nv)
    for i in range(nv):
        var pr = _project_point(Vec3(city_mesh.positions[i * 3], city_mesh.positions[i * 3 + 1], city_mesh.positions[i * 3 + 2]), cam, w, h, focal)
        ok_v.append(pr[0]); sx.append(pr[1]); sy.append(pr[2]); sz.append(pr[3])

    for ti in range(nt):
        var i0 = city_mesh.indices[ti * 3]
        var i1 = city_mesh.indices[ti * 3 + 1]
        var i2 = city_mesh.indices[ti * 3 + 2]
        if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
            continue
        if not (ok_v[i0] and ok_v[i1] and ok_v[i2]):
            continue
        var ax = sx[i0]; var ay = sy[i0]; var az = sz[i0]
        var bx = sx[i1]; var by = sy[i1]; var bz = sz[i1]
        var cx = sx[i2]; var cy = sy[i2]; var cz = sz[i2]
        var area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < Float32(1e-3):
            continue
        var inv_a = Float32(1.0) / area
        var x0 = max(0, Int(floor(min(ax, min(bx, cx)))))
        var x1 = min(w - 1, Int(floor(max(ax, max(bx, cx)))))
        var y0 = max(0, Int(floor(min(ay, min(by, cy)))))
        var y1 = min(h - 1, Int(floor(max(ay, max(by, cy)))))
        var u0 = city_mesh.texcoords[i0 * 2]; var v0 = city_mesh.texcoords[i0 * 2 + 1]
        var u1 = city_mesh.texcoords[i1 * 2]; var v1 = city_mesh.texcoords[i1 * 2 + 1]
        var u2 = city_mesh.texcoords[i2 * 2]; var v2 = city_mesh.texcoords[i2 * 2 + 1]

        for y in range(y0, y1 + 1):
            var fy = Float32(y) + Float32(0.5)
            var row = y * w
            for x in range(x0, x1 + 1):
                var fx = Float32(x) + Float32(0.5)
                var w0 = ((bx - fx) * (cy - fy) - (by - fy) * (cx - fx)) * inv_a
                var w1 = ((cx - fx) * (ay - fy) - (cy - fy) * (ax - fx)) * inv_a
                var w2 = Float32(1.0) - w0 - w1
                if w0 < Float32(0.0) or w1 < Float32(0.0) or w2 < Float32(0.0):
                    continue
                var z = w0 * az + w1 * bz + w2 * cz
                var pidx = row + x
                if z < zbuf[pidx]:
                    zbuf[pidx] = z
                    var uu = w0 * u0 + w1 * u1 + w2 * u2
                    var vv = w0 * v0 + w1 * v1 + w2 * v2
                    var tx = Int(floor((uu - floor(uu)) * Float32(128.0))) & 127
                    var ty = Int(floor((vv - floor(vv)) * Float32(128.0))) & 127
                    var ep = emi_tex[ty * 128 + tx]
                    var haze = _clamp01(z / Float32(1400.0))
                    var br = Float32(34.0) + Float32((ep >> 16) & 255) * Float32(0.85)
                    var bg = Float32(42.0) + Float32((ep >> 8) & 255) * Float32(0.85)
                    var bb = Float32(62.0) + Float32(ep & 255) * Float32(0.85)
                    # Blend twilight purple-amber aerial perspective haze
                    var r_out = br * (Float32(1.0) - haze) + Float32(118.0) * haze
                    var g_out = bg * (Float32(1.0) - haze) + Float32(82.0) * haze
                    var b_out = bb * (Float32(1.0) - haze) + Float32(106.0) * haze
                    pixels[pidx] = _pack_argb(255, Int(r_out), Int(g_out), Int(b_out))

    # 3. Illuminated Ferris wheel landmark (Cosmo Clock-style magenta/cyan LED rim)
    var wheel = build_ferris_wheel_mesh()
    var wnv = len(wheel.positions) // 3
    for wi in range(wnv):
        var pr = _project_point(Vec3(wheel.positions[wi * 3], wheel.positions[wi * 3 + 1], wheel.positions[wi * 3 + 2]), cam, w, h, focal)
        if pr[0]:
            var px = Int(pr[1])
            var py = Int(pr[2])
            if px >= 1 and px < w - 1 and py >= 1 and py < h - 1 and pr[3] < zbuf[py * w + px]:
                var phase = Float32(wi % 12) / Float32(12.0) + sky_cfg.time_sec * Float32(0.5)
                var lr = Int(Float32(180.0) + Float32(75.0) * sin(phase * Float32(6.283)))
                var lg = Int(Float32(90.0) + Float32(95.0) * cos(phase * Float32(6.283)))
                var lb = Int(Float32(185.0) + Float32(70.0) * sin(phase * Float32(6.283) + Float32(2.0)))
                pixels[py * w + px] = _pack_argb(255, lr, lg, lb)

    # 4. Glowing red rooftop aviation beacons
    for bi in range(len(beacons)):
        var pr = _project_point(beacons[bi], cam, w, h, focal)
        if pr[0]:
            var px = Int(pr[1])
            var py = Int(pr[2])
            if px >= 1 and px < w - 1 and py >= 1 and py < h - 1:
                pixels[py * w + px] = _pack_argb(255, 255, 42, 36)

    # 5. Rippled planar water reflection of skyline + Ferris wheel lights below horizon
    var water_start = max(1, min(h - 2, (h * 52) // 100))
    for y in range(water_start, h):
        var dist_from_hor = y - water_start
        var src_y = max(0, water_start - dist_from_hor)
        var ripple_amp = Float32(1.5) + Float32(dist_from_hor) * Float32(0.06)
        var wave_shift = Int(sin(Float32(y) * Float32(0.45) + sky_cfg.time_sec * Float32(3.0)) * ripple_amp)
        var refl_alpha = Float32(0.52) * max(Float32(0.25), Float32(1.0) - Float32(dist_from_hor) / Float32(max(1, h - water_start)))
        for x in range(w):
            var pidx = y * w + x
            if zbuf[pidx] < Float32(1.0e8):
                continue
            var sx_i = max(0, min(w - 1, x + wave_shift))
            var sp = pixels[src_y * w + sx_i]
            var dp = pixels[pidx]
            var inv = Float32(1.0) - refl_alpha
            var rr = Int(Float32((dp >> 16) & 255) * inv + Float32((sp >> 16) & 255) * refl_alpha)
            var gg = Int(Float32((dp >> 8) & 255) * inv + Float32((sp >> 8) & 255) * refl_alpha)
            var bb = Int(Float32(dp & 255) * inv + Float32(sp & 255) * refl_alpha)
            pixels[pidx] = _pack_argb(255, rr, gg, bb)

    if enable_motion_blur:
        return apply_velocity_motion_blur(pixels, w, h, cam.speed_mps, max(Float32(0.5), cam.pos.y), 7)
    return pixels^


def render_twilight_city_flyover(
    dataset: CityDataset,
    path: DroneSplinePath,
    width: Int = 256,
    height: Int = 144,
    frame_count: Int = 24,
    fps: Int = 24,
    gif_out: String = "",
    y4m_out: String = "",
    hero_png_out: String = "",
) -> Tuple[Bool, Int, Bool, Bool, Bool]:
    """Renders the full spline flyover sequence and writes requested `.gif`, `.y4m`, and hero `.png`."""
    var nf = max(2, frame_count)
    var dur = max(Float32(1.0), path.duration_sec())
    var frames = List[List[UInt32]](capacity=nf)
    for fi in range(nf):
        var t = Float32(fi) / Float32(nf - 1) * dur
        var cam = evaluate_drone_spline(path, t)
        var sky = SunsetSkyConfig.yokohama_dusk()
        sky.time_sec = t
        frames.append(render_twilight_city_frame(dataset, cam, width, height, sky, True))

    var w_gif = False
    if gif_out.byte_length() > 0:
        var pdir = parent_directory(gif_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        w_gif = write_animated_gif(gif_out, frames, width, height, max(2, 100 // max(1, fps)))

    var w_y4m = False
    if y4m_out.byte_length() > 0:
        var pdir = parent_directory(y4m_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        w_y4m = write_y4m_video(y4m_out, frames, width, height, fps)

    var w_png = False
    if hero_png_out.byte_length() > 0:
        var pdir = parent_directory(hero_png_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var f0 = frames[0].copy()
        var png = encode_png(f0, width, height, "Flint TwilightCity Hero", alpha=False)
        w_png = write_file_durable(hero_png_out, png)

    return (True, len(frames), w_gif, w_y4m, w_png)
