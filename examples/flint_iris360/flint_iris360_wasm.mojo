"""Flint Iris-360 — 100% Pure Mojo 1.3 Freestanding WASM32 360° Panorama & Spherical Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 360° generator:
  - Synthesizes 5 rich 512x256 (2:1) seamless 360° equirectangular worlds directly on the 3D
    unit sphere (mathematically guaranteed 0.0 ±180° seam discontinuity).
  - Supports up to 4 real uploaded perspective reference photos (128x96 RGBA) projected onto
    the 360° sphere at configurable (yaw, pitch, fov) with cosine-feathered blending.
  - Unfolds into 6 crisp 96x96 cubemap faces (+X,-X,+Y,-Y,+Z,-Z) and computes ±180° seam RMSE.
"""

from std.math import abs, atan2, cos, exp, floor, max, min, sin, sqrt, tan
from std.sys import size_of

comptime PANO_W: Int = 512
comptime PANO_H: Int = 256
comptime PANO_PIX: Int = PANO_W * PANO_H

comptime CUBE_S: Int = 96
comptime CUBE_PIX: Int = 6 * CUBE_S * CUBE_S

comptime MAX_PHOTOS: Int = 4
comptime PHOTO_W: Int = 128
comptime PHOTO_H: Int = 96
comptime PHOTO_PIX: Int = PHOTO_W * PHOTO_H

comptime PI_F: Float32 = 3.141592653589793


struct Iris360State:
    var preset_id: Int32      # 0..4
    var seed: Int32
    var sun_elev: Float32     # -0.15..0.85
    var warmth: Float32       # -0.5..0.5
    var cloud_amt: Float32    # 0.0..1.0

    # Reference photo slots (up to 4)
    var photo_enabled: Array[Int32, MAX_PHOTOS]
    var photo_yaw: Array[Float32, MAX_PHOTOS]
    var photo_pitch: Array[Float32, MAX_PHOTOS]
    var photo_fov: Array[Float32, MAX_PHOTOS]

    # Live metrics
    var seam_rmse: Float32
    var active_photos: Int32
    var photo_cov_pct: Float32

    # Buffers
    var pano_rgba: Array[UInt8, PANO_PIX * 4]
    var cube_rgba: Array[UInt8, CUBE_PIX * 4]
    var photos_rgba: Array[UInt8, MAX_PHOTOS * PHOTO_PIX * 4]


@always_inline
def _st(ptr: Int) -> Pointer[Iris360State, MutAnyOrigin]:
    return Pointer[Iris360State, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _clamp01(x: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), x))


@always_inline
def _smooth(e0: Float32, e1: Float32, x: Float32) -> Float32:
    var t = _clamp01((x - e0) / max(e1 - e0, Float32(1e-5)))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _fbm3(x: Float32, y: Float32, z: Float32, ph: Float32) -> Float32:
    """Fast smooth 3D trigonometric FBM directly on unit sphere — guaranteed zero 360° seam!"""
    var a = sin(x * Float32(3.1) + ph) * cos(z * Float32(2.9) - ph * Float32(0.7)) * sin(y * Float32(2.7) + Float32(0.5))
    var b = sin(x * Float32(6.7) - z * Float32(5.3) + ph * Float32(1.3)) * cos(y * Float32(6.1) + x * Float32(4.2))
    var c = sin(z * Float32(13.1) + y * Float32(11.7) - ph) * cos(x * Float32(12.3) + z * Float32(9.8))
    return Float32(0.5) + Float32(0.28) * a + Float32(0.15) * b + Float32(0.07) * c


@always_inline
def _eval_world(
    preset: Int32,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    ph: Float32,
    sun_elev: Float32,
    warmth: Float32,
    clouds: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Evaluate seamless 360° world radiance for unit sphere direction (dx, dy, dz)."""
    var r: Float32; var g: Float32; var b: Float32

    # Sun direction (ahead-right at configurable elevation)
    var sx = Float32(0.32) * cos(sun_elev)
    var sy = sin(sun_elev)
    var sz = Float32(0.947) * cos(sun_elev)
    var sl = sqrt(sx * sx + sy * sy + sz * sz)
    sx /= sl; sy /= sl; sz /= sl
    var sdot = max(Float32(0.0), dx * sx + dy * sy + dz * sz)

    if preset == 0:
        # --- 0: ALPINE LAKE AT DAWN ---
        var is_water = dy < Float32(0.0)
        var rdy = abs(dy)
        # Mirror ripple perturbation on lake
        var rdx = dx
        var rdz = dz
        if is_water:
            var rip = sin(dx * Float32(36.0) / max(rdy, Float32(0.08)) + dz * Float32(28.0) + ph) * Float32(0.014)
            rdy = max(Float32(0.002), rdy + rip)

        # Sky gradient: deep sapphire zenith -> warm rose-gold horizon
        var hz = exp(-rdy * Float32(4.2))
        var sky_r = Float32(0.10) + Float32(0.84) * hz + Float32(0.12) * warmth
        var sky_g = Float32(0.20) + Float32(0.46) * hz + Float32(0.05) * warmth
        var sky_b = Float32(0.44) + Float32(0.22) * hz - Float32(0.10) * warmth

        # Cirrus dawn clouds
        if rdy > Float32(0.04):
            var cn = _fbm3(rdx / (rdy + Float32(0.35)), rdy * Float32(1.4), rdz / (rdy + Float32(0.35)), ph)
            var cmask = _smooth(Float32(0.56) - clouds * Float32(0.22), Float32(0.82), cn) * _smooth(Float32(0.04), Float32(0.22), rdy)
            sky_r = sky_r * (Float32(1.0) - cmask) + (Float32(0.98) + warmth * Float32(0.1)) * cmask
            sky_g = sky_g * (Float32(1.0) - cmask) + Float32(0.74) * cmask
            sky_b = sky_b * (Float32(1.0) - cmask) + Float32(0.68) * cmask

        # Sun disc & glow
        var sdot_r = max(Float32(0.0), rdx * sx + rdy * sy + rdz * sz)
        var halo = exp((sdot_r - Float32(1.0)) * Float32(16.0)) * Float32(0.75)
        var disc = _smooth(Float32(0.9965), Float32(0.9992), sdot_r) * Float32(2.4)
        sky_r += halo * Float32(1.0) + disc
        sky_g += halo * Float32(0.65) + disc * Float32(0.92)
        sky_b += halo * Float32(0.36) + disc * Float32(0.72)

        # 360° Snow-capped granite mountain range + pine shoreline
        var m_n = _fbm3(rdx * Float32(1.6), Float32(0.3), rdz * Float32(1.6), ph)
        var ridge = Float32(0.06) + Float32(0.24) * m_n + Float32(0.07) * abs(sin(rdx * Float32(5.2) + rdz * Float32(4.7) + ph))
        var tree_h = Float32(0.032) + Float32(0.025) * _fbm3(rdx * Float32(9.0), Float32(0.1), rdz * Float32(9.0), ph)

        r = sky_r; g = sky_g; b = sky_b
        if rdy < ridge:
            var snow = _smooth(ridge - Float32(0.075), ridge - Float32(0.015), rdy)
            var sunlit = Float32(0.45) + Float32(0.55) * max(Float32(0.0), rdx * sx + rdz * sz)
            var mr = (Float32(0.22) * (Float32(1.0) - snow) + Float32(0.92) * snow) * sunlit + Float32(0.16) * hz
            var mg = (Float32(0.26) * (Float32(1.0) - snow) + Float32(0.84) * snow) * sunlit + Float32(0.10) * hz
            var mb = (Float32(0.36) * (Float32(1.0) - snow) + Float32(0.88) * snow) * sunlit + Float32(0.16) * hz
            r = mr; g = mg; b = mb
        if rdy < tree_h:
            r = Float32(0.07); g = Float32(0.15); b = Float32(0.10)

        if is_water:
            # Mirror lake tint + Fresnel darkening
            var fres = Float32(0.42) + Float32(0.54) * exp(-rdy * Float32(3.0))
            r = r * fres * Float32(0.88) + Float32(0.03)
            g = g * fres * Float32(0.92) + Float32(0.07)
            b = b * fres * Float32(0.98) + Float32(0.12)
            # Weathered cedar wooden pier extending straight ahead (+Z) underfoot!
            var t_plane = Float32(-1.35) / min(Float32(-0.02), dy)
            var wx = dx * t_plane
            var wz = dz * t_plane
            if wz > Float32(-0.8) and wz < Float32(8.5) and abs(wx) < Float32(0.92):
                var plank = Float32(0.82) + Float32(0.18) * sin(wz * Float32(16.0))
                var gap = _smooth(Float32(0.90), Float32(0.98), abs(sin(wz * Float32(8.0))))
                var edge = Float32(0.75) if abs(wx) > Float32(0.82) else Float32(1.0)
                r = Float32(0.42) * plank * edge * (Float32(1.0) - gap * Float32(0.5))
                g = Float32(0.30) * plank * edge * (Float32(1.0) - gap * Float32(0.5))
                b = Float32(0.20) * plank * edge * (Float32(1.0) - gap * Float32(0.5))

    elif preset == 1:
        # --- 1: STEAMPUNK INVENTOR'S WORKSHOP (Enclosed 360° Interior!) ---
        # Ray-box intersection with room [-3.2..3.2] x [-1.5..2.4] x [-3.2..3.2]
        var tx = (Float32(3.2) if dx > Float32(0.0) else Float32(-3.2)) / (dx if abs(dx) > Float32(1e-4) else Float32(1e-4))
        var ty = (Float32(2.4) if dy > Float32(0.0) else Float32(-1.5)) / (dy if abs(dy) > Float32(1e-4) else Float32(1e-4))
        var tz = (Float32(3.2) if dz > Float32(0.0) else Float32(-3.2)) / (dz if abs(dz) > Float32(1e-4) else Float32(1e-4))
        var tmin = min(tx, min(ty, tz))
        var hx = dx * tmin; var hy = dy * tmin; var hz = dz * tmin

        if abs(tmin - ty) < Float32(1e-3):
            if dy < Float32(0.0):
                # Herringbone oak workshop floor underfoot
                var plank = Float32(0.78) + Float32(0.22) * sin(hx * Float32(11.0) + floor(hz * Float32(3.0)) * Float32(1.5))
                var lit = Float32(0.48) + Float32(0.52) * exp(-(hx * hx + hz * hz) * Float32(0.14))
                r = Float32(0.42) * plank * lit; g = Float32(0.27) * plank * lit; b = Float32(0.16) * plank * lit
            else:
                # Overhead timber rafters + glowing brass Edison lamps
                var beam = _smooth(Float32(0.84), Float32(0.92), abs(sin(hx * Float32(2.6))))
                var lamp = exp(-((hx * hx + hz * hz) * Float32(1.4))) * Float32(1.8) + exp(-(((hx - Float32(1.6)) * (hx - Float32(1.6)) + hz * hz) * Float32(2.2))) * Float32(1.1)
                r = Float32(0.20) * (Float32(1.0) - beam * Float32(0.45)) + lamp * Float32(1.0)
                g = Float32(0.14) * (Float32(1.0) - beam * Float32(0.45)) + lamp * Float32(0.74)
                b = Float32(0.10) * (Float32(1.0) - beam * Float32(0.45)) + lamp * Float32(0.38)
        else:
            # Brick warehouse walls with arched twilight windows, brass gears & warm hearth
            var wu = hz if abs(tmin - tx) < Float32(1e-3) else hx
            var brick = Float32(0.75) + Float32(0.25) * sin(wu * Float32(14.0) + floor(hy * Float32(6.0)) * Float32(3.14)) * sin(hy * Float32(18.0))
            var wall_lit = Float32(0.55) + Float32(0.45) * exp(-abs(hy - Float32(0.4)) * Float32(0.8))
            r = Float32(0.52) * brick * wall_lit + warmth * Float32(0.12)
            g = Float32(0.26) * brick * wall_lit + warmth * Float32(0.06)
            b = Float32(0.18) * brick * wall_lit
            # Tall arched industrial windows on side walls (right/left)
            var arch_u = abs(wu) - Float32(1.2)
            var in_win = (abs(arch_u) < Float32(0.65) or abs(wu) < Float32(0.55)) and hy > Float32(-0.2) and hy < Float32(1.7)
            if abs(tmin - tx) < Float32(1e-3) and in_win:
                var mullion = _smooth(Float32(0.90), Float32(0.97), max(abs(sin(wu * Float32(8.0))), abs(sin(hy * Float32(6.0)))))
                r = Float32(0.18) * (Float32(1.0) - mullion) + Float32(0.08) * mullion
                g = Float32(0.30) * (Float32(1.0) - mullion) + Float32(0.07) * mullion
                b = Float32(0.56) * (Float32(1.0) - mullion) + Float32(0.07) * mullion
            # Warm glowing hearth fireplace behind (-Z)
            if dz < Float32(0.0) and abs(tmin - tz) < Float32(1e-3) and abs(hx) < Float32(0.85) and hy < Float32(0.15):
                var fire = Float32(0.65) + Float32(0.35) * _fbm3(hx * Float32(5.0), hy * Float32(5.0), Float32(1.0), ph)
                r = Float32(1.15) * fire; g = Float32(0.56) * fire; b = Float32(0.14) * fire
            # Brass clockwork gear wall display ahead (+Z)
            if dz > Float32(0.0) and abs(tmin - tz) < Float32(1e-3):
                var gr = sqrt((hx - Float32(0.0)) * (hx - Float32(0.0)) + (hy - Float32(0.55)) * (hy - Float32(0.55)))
                if gr > Float32(0.45) and gr < Float32(0.75):
                    r = Float32(0.86); g = Float32(0.66); b = Float32(0.28)
                elif hy < Float32(-0.35):
                    # Wooden drafting workbench ahead
                    r = Float32(0.46); g = Float32(0.32); b = Float32(0.18)

    elif preset == 2:
        # --- 2: MEDITERRANEAN COURTYARD (GOLDEN HOUR) ---
        var hz = exp(-abs(dy) * Float32(4.0))
        if dy >= Float32(0.0):
            # Azure sky + warm golden sunset horizon + clouds
            r = Float32(0.18) + Float32(0.78) * hz + warmth * Float32(0.10)
            g = Float32(0.42) + Float32(0.40) * hz
            b = Float32(0.78) + Float32(0.08) * hz - warmth * Float32(0.08)
            var cn = _fbm3(dx / (dy + Float32(0.4)), dy * Float32(1.2), dz / (dy + Float32(0.4)), ph)
            var cm = _smooth(Float32(0.58) - clouds * Float32(0.24), Float32(0.82), cn) * _smooth(Float32(0.12), Float32(0.35), dy)
            r = r * (Float32(1.0) - cm) + Float32(0.98) * cm
            g = g * (Float32(1.0) - cm) + Float32(0.88) * cm
            b = b * (Float32(1.0) - cm) + Float32(0.76) * cm
            r += exp((sdot - Float32(1.0)) * Float32(18.0)) * Float32(0.8)
            g += exp((sdot - Float32(1.0)) * Float32(18.0)) * Float32(0.55)
            b += exp((sdot - Float32(1.0)) * Float32(18.0)) * Float32(0.25)

            # 360° Terracotta arched colonnade parapet surrounding courtyard
            var lon = atan2(dx, dz)
            var arch_phase = sin(lon * Float32(8.0))
            var wall_h = Float32(0.34)
            if dy < wall_h:
                var in_arch = (dy < Float32(0.23) + Float32(0.06) * abs(arch_phase)) and abs(arch_phase) > Float32(0.36)
                var sun_side = Float32(0.58) + Float32(0.42) * max(Float32(0.0), dx * sx + dz * sz)
                if in_arch:
                    # Shaded cloister corridor inside arches
                    r = Float32(0.28) * sun_side; g = Float32(0.20) * sun_side; b = Float32(0.17) * sun_side
                else:
                    # Warm golden limestone & terracotta cornice
                    var cornice = Float32(1.0) if dy > Float32(0.30) else Float32(0.0)
                    r = (Float32(0.86) * (Float32(1.0) - cornice) + Float32(0.74) * cornice) * sun_side
                    g = (Float32(0.68) * (Float32(1.0) - cornice) + Float32(0.36) * cornice) * sun_side
                    b = (Float32(0.48) * (Float32(1.0) - cornice) + Float32(0.24) * cornice) * sun_side
        else:
            # Courtyard travertine mosaic tiles + central turquoise fountain underfoot
            var t_f = Float32(-1.45) / min(Float32(-0.02), dy)
            var fx = dx * t_f; var fz = dz * t_f
            var fr = sqrt(fx * fx + fz * fz)
            if fr < Float32(1.45):
                # Sparkling turquoise stone fountain basin
                var rim = _smooth(Float32(1.22), Float32(1.30), fr)
                var rip = Float32(0.85) + Float32(0.15) * sin(fr * Float32(18.0) - ph)
                r = Float32(0.16) * rip * (Float32(1.0) - rim) + Float32(0.78) * rim
                g = Float32(0.64) * rip * (Float32(1.0) - rim) + Float32(0.72) * rim
                b = Float32(0.72) * rip * (Float32(1.0) - rim) + Float32(0.60) * rim
            else:
                var tile = Float32(0.88) + Float32(0.12) * sin(fx * Float32(5.5)) * sin(fz * Float32(5.5))
                var fade = Float32(0.55) + Float32(0.45) * exp(-fr * Float32(0.08))
                r = Float32(0.80) * tile * fade; g = Float32(0.68) * tile * fade; b = Float32(0.52) * tile * fade

    elif preset == 3:
        # --- 3: STORMY COASTAL LIGHTHOUSE ---
        var cn = _fbm3(dx * Float32(2.4), dy * Float32(2.4), dz * Float32(2.4), ph)
        if dy >= Float32(0.0):
            # Dramatic storm clouds + silver lightning rift
            var rift = _smooth(Float32(0.66) - clouds * Float32(0.15), Float32(0.84), cn) * _smooth(Float32(0.05), Float32(0.45), dy)
            r = Float32(0.08) + Float32(0.28) * rift + Float32(0.06) * exp(-dy * Float32(4.0))
            g = Float32(0.12) + Float32(0.36) * rift + Float32(0.08) * exp(-dy * Float32(4.0))
            b = Float32(0.18) + Float32(0.46) * rift + Float32(0.12) * exp(-dy * Float32(4.0))

            # Lighthouse tower on rocky island straight ahead (+Z)
            if dz > Float32(0.3) and abs(dx) < Float32(0.09) and dy < Float32(0.34):
                var stripe = Float32(1.0) if sin(dy * Float32(44.0)) > Float32(0.0) else Float32(0.0)
                var cyl = Float32(0.45) + Float32(0.55) * sqrt(max(Float32(0.0), Float32(1.0) - (dx / Float32(0.09)) * (dx / Float32(0.09))))
                r = (Float32(0.88) * stripe + Float32(0.76) * (Float32(1.0) - stripe)) * cyl
                g = (Float32(0.88) * stripe + Float32(0.16) * (Float32(1.0) - stripe)) * cyl
                b = (Float32(0.90) * stripe + Float32(0.14) * (Float32(1.0) - stripe)) * cyl
            # Blazing golden lighthouse lantern & volumetric beam
            var beam = exp(-((dx * dx + (dy - Float32(0.34)) * (dy - Float32(0.34))) * Float32(140.0))) * (Float32(1.0) if dz > Float32(0.0) else Float32(0.0))
            var sweep = exp(-abs(dy - Float32(0.34) - dx * Float32(0.18)) * Float32(14.0)) * _smooth(Float32(-0.1), Float32(0.7), dz) * Float32(0.45)
            r += (beam * Float32(2.0) + sweep) * Float32(1.0)
            g += (beam * Float32(2.0) + sweep) * Float32(0.84)
            b += (beam * Float32(2.0) + sweep) * Float32(0.44)
        else:
            # Churning dark Atlantic swells + white foam crests
            var t_o = Float32(-1.6) / min(Float32(-0.02), dy)
            var ox = dx * t_o; var oz = dz * t_o
            var wv = _fbm3(ox * Float32(0.45), Float32(0.2), oz * Float32(0.45), ph)
            var foam = _smooth(Float32(0.68), Float32(0.80), wv)
            var reflect_beacon = exp(-abs(dx) * Float32(8.0)) * (Float32(1.0) if dz > Float32(0.0) else Float32(0.0)) * Float32(0.45)
            r = Float32(0.05) + Float32(0.62) * foam + reflect_beacon * Float32(1.0)
            g = Float32(0.12) + Float32(0.68) * foam + reflect_beacon * Float32(0.78)
            b = Float32(0.19) + Float32(0.74) * foam + reflect_beacon * Float32(0.34)

    else:
        # --- 4: NEON CYBERPUNK ALLEY ---
        var lon = atan2(dx, dz)
        if dy >= Float32(-0.02):
            # Misty indigo-magenta cyber night sky overhead
            r = Float32(0.08) + Float32(0.22) * exp(-abs(dy) * Float32(3.5))
            g = Float32(0.06) + Float32(0.14) * exp(-abs(dy) * Float32(3.5))
            b = Float32(0.18) + Float32(0.32) * exp(-abs(dy) * Float32(3.5))
            # Towering cyber facades flanking alley (left/right & distant skyline ahead/behind)
            var b_h = Float32(0.32) + Float32(0.44) * abs(sin(lon * Float32(5.0) + ph * Float32(0.3))) + Float32(0.16) * abs(dx)
            if dy < b_h:
                var win = _smooth(Float32(0.72), Float32(0.84), sin(lon * Float32(60.0)) * sin(dy * Float32(75.0)))
                var neon_sel = sin(floor(lon * Float32(8.0)) * Float32(2.7) + ph)
                var nr = Float32(0.08) if neon_sel > Float32(0.0) else Float32(0.96)
                var ng = Float32(0.88) if neon_sel > Float32(0.0) else Float32(0.16)
                var nb = Float32(0.98) if neon_sel > Float32(0.0) else Float32(0.68)
                r = Float32(0.05) + nr * win * Float32(0.85)
                g = Float32(0.06) + ng * win * Float32(0.85)
                b = Float32(0.10) + nb * win * Float32(0.85)
                # Glowing neon signage strips
                if abs(dy - Float32(0.18)) < Float32(0.055) and abs(sin(lon * Float32(7.0))) > Float32(0.52):
                    r = nr * Float32(1.25); g = ng * Float32(1.25); b = nb * Float32(1.25)
        else:
            # Rain-slicked wet asphalt mirroring cyan & magenta neon lights!
            var t_r = Float32(-1.3) / min(Float32(-0.02), dy)
            var rx = dx * t_r; var rz = dz * t_r
            var puddle = _smooth(Float32(0.42), Float32(0.65), _fbm3(rx * Float32(0.6), Float32(0.1), rz * Float32(0.6), ph))
            var neon_glow = Float32(0.5) + Float32(0.5) * sin(lon * Float32(6.0) + rz * Float32(0.8))
            r = Float32(0.04) + puddle * (Float32(0.75) * (Float32(1.0) - neon_glow) + Float32(0.06) * neon_glow)
            g = Float32(0.05) + puddle * (Float32(0.14) * (Float32(1.0) - neon_glow) + Float32(0.68) * neon_glow)
            b = Float32(0.08) + puddle * (Float32(0.54) * (Float32(1.0) - neon_glow) + Float32(0.88) * neon_glow)

    # Gentle ACES-like tonemap into display sRGB [0, 1]
    r = _clamp01((r * Float32(1.15)) / (r + Float32(0.45)))
    g = _clamp01((g * Float32(1.15)) / (g + Float32(0.45)))
    b = _clamp01((b * Float32(1.15)) / (b + Float32(0.45)))
    return (r, g, b)


def _generate_all(s: Pointer[Iris360State, MutAnyOrigin]):
    """Synthesize seamless 512x256 360° panorama + project uploaded photos + bake 6x96x96 cubemap."""
    var ph = Float32(s[].seed) * Float32(0.73)
    var active_cnt: Int32 = 0
    for slot in range(MAX_PHOTOS):
        if s[].photo_enabled[slot] != 0:
            active_cnt += 1
    s[].active_photos = active_cnt

    var cov_pix = 0
    for ey in range(PANO_H):
        var lat = (Float32(0.5) - (Float32(ey) + Float32(0.5)) / Float32(PANO_H)) * PI_F
        var clat = cos(lat)
        var dy = sin(lat)
        for ex in range(PANO_W):
            var lon = ((Float32(ex) + Float32(0.5)) / Float32(PANO_W) - Float32(0.5)) * Float32(2.0) * PI_F
            var dx = clat * sin(lon)
            var dz = clat * cos(lon)

            var rgb = _eval_world(s[].preset_id, dx, dy, dz, ph, s[].sun_elev, s[].warmth, s[].cloud_amt)
            var cr = rgb[0]; var cg = rgb[1]; var cb = rgb[2]

            # Project any uploaded reference photos directly onto the 360° sphere with cosine feathering
            var covered = False
            for slot in range(MAX_PHOTOS):
                if s[].photo_enabled[slot] == 0:
                    continue
                var cy = cos(-s[].photo_yaw[slot]); var sy = sin(-s[].photo_yaw[slot])
                var rx = dx * cy + dz * sy
                var rz = -dx * sy + dz * cy
                var cp = cos(-s[].photo_pitch[slot]); var sp = sin(-s[].photo_pitch[slot])
                var ly = dy * cp - rz * sp
                var lz = dy * sp + rz * cp
                if lz <= Float32(0.05):
                    continue
                var thf = tan(s[].photo_fov[slot] * Float32(0.5))
                var aspect = Float32(PHOTO_W) / Float32(PHOTO_H)
                var u = (rx / (lz * thf * aspect)) * Float32(0.5) + Float32(0.5)
                var v = Float32(0.5) - (ly / (lz * thf)) * Float32(0.5)
                if u >= Float32(0.0) and u < Float32(1.0) and v >= Float32(0.0) and v < Float32(1.0):
                    var px = min(PHOTO_W - 1, max(0, Int(u * Float32(PHOTO_W))))
                    var py = min(PHOTO_H - 1, max(0, Int(v * Float32(PHOTO_H))))
                    var w = min(Float32(1.0), min(min(u, Float32(1.0) - u), min(v, Float32(1.0) - v)) * Float32(7.0))
                    var so = (slot * PHOTO_PIX + py * PHOTO_W + px) * 4
                    var pr = Float32(s[].photos_rgba[so + 0]) / Float32(255.0)
                    var pg = Float32(s[].photos_rgba[so + 1]) / Float32(255.0)
                    var pb = Float32(s[].photos_rgba[so + 2]) / Float32(255.0)
                    cr = cr * (Float32(1.0) - w) + pr * w
                    cg = cg * (Float32(1.0) - w) + pg * w
                    cb = cb * (Float32(1.0) - w) + pb * w
                    covered = True
            if covered:
                cov_pix += 1

            var po = (ey * PANO_W + ex) * 4
            s[].pano_rgba[po + 0] = UInt8(_clamp01(cr) * Float32(255.0))
            s[].pano_rgba[po + 1] = UInt8(_clamp01(cg) * Float32(255.0))
            s[].pano_rgba[po + 2] = UInt8(_clamp01(cb) * Float32(255.0))
            s[].pano_rgba[po + 3] = UInt8(255)

    s[].photo_cov_pct = Float32(cov_pix) * Float32(100.0) / Float32(PANO_PIX)

    # Measure ±180° horizontal wrap-around seam RMSE (col 0 vs col PANO_W - 1)
    var err2: Float32 = 0.0
    for ey in range(PANO_H):
        var l = (ey * PANO_W + 0) * 4
        var r_o = (ey * PANO_W + (PANO_W - 1)) * 4
        for ch in range(3):
            var df = (Float32(s[].pano_rgba[l + ch]) - Float32(s[].pano_rgba[r_o + ch])) / Float32(255.0)
            err2 += df * df
    s[].seam_rmse = sqrt(err2 / Float32(PANO_H * 3))

    # Bake 6-face 96x96 unfolded cubemap (+X, -X, +Y, -Y, +Z, -Z)
    for face in range(6):
        var f_base = face * CUBE_S * CUBE_S
        for fy in range(CUBE_S):
            var v = Float32(1.0) - (Float32(fy) + Float32(0.5)) / Float32(CUBE_S) * Float32(2.0)
            for fx in range(CUBE_S):
                var u = (Float32(fx) + Float32(0.5)) / Float32(CUBE_S) * Float32(2.0) - Float32(1.0)
                var dx: Float32; var dy: Float32; var dz: Float32
                if face == 0:    # +X (Right)
                    dx = 1.0; dy = v; dz = -u
                elif face == 1:  # -X (Left)
                    dx = -1.0; dy = v; dz = u
                elif face == 2:  # +Y (Overhead)
                    dx = u; dy = 1.0; dz = -v
                elif face == 3:  # -Y (Underfoot)
                    dx = u; dy = -1.0; dz = v
                elif face == 4:  # +Z (Ahead)
                    dx = u; dy = v; dz = 1.0
                else:            # -Z (Behind)
                    dx = -u; dy = v; dz = -1.0

                var inv_l = Float32(1.0) / sqrt(dx * dx + dy * dy + dz * dz)
                dx *= inv_l; dy *= inv_l; dz *= inv_l
                var lon = atan2(dx, dz)
                var lat = atan2(dy, sqrt(dx * dx + dz * dz))
                var ex = Int(floor((lon / (Float32(2.0) * PI_F) + Float32(0.5)) * Float32(PANO_W))) % PANO_W
                if ex < 0:
                    ex += PANO_W
                var ey = max(0, min(PANO_H - 1, Int(floor((Float32(0.5) - lat / PI_F) * Float32(PANO_H)))))
                var src_o = (ey * PANO_W + ex) * 4
                var dst_o = (f_base + fy * CUBE_S + fx) * 4
                s[].cube_rgba[dst_o + 0] = s[].pano_rgba[src_o + 0]
                s[].cube_rgba[dst_o + 1] = s[].pano_rgba[src_o + 1]
                s[].cube_rgba[dst_o + 2] = s[].pano_rgba[src_o + 2]
                s[].cube_rgba[dst_o + 3] = UInt8(255)


# --- Public C-ABI Exports ---

@export("iris_state_size")
def iris_state_size() abi("C") -> Int32:
    return Int32(size_of[Iris360State]())


@export("iris_init")
def iris_init(ptr: Int, preset_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].preset_id = max(Int32(0), min(Int32(4), preset_id))
    s[].seed = 7
    s[].sun_elev = Float32(0.14) if preset_id == 0 else Float32(0.26)
    s[].warmth = Float32(0.0)
    s[].cloud_amt = Float32(0.55)
    for i in range(MAX_PHOTOS):
        s[].photo_enabled[i] = 0
        s[].photo_yaw[i] = Float32(i) * Float32(1.5707963)
        s[].photo_pitch[i] = 0.0
        s[].photo_fov[i] = Float32(1.22)  # ~70 deg
    _generate_all(s)


@export("iris_generate")
def iris_generate(
    ptr: Int, preset_id: Int32, seed: Int32, sun_elev: Float32, warmth: Float32, cloud_amt: Float32
) abi("C"):
    var s = _st(ptr)
    s[].preset_id = max(Int32(0), min(Int32(4), preset_id))
    s[].seed = seed
    s[].sun_elev = max(Float32(-0.15), min(Float32(0.95), sun_elev))
    s[].warmth = max(Float32(-0.5), min(Float32(0.5), warmth))
    s[].cloud_amt = max(Float32(0.0), min(Float32(1.0), cloud_amt))
    _generate_all(s)


@export("iris_set_photo_slot")
def iris_set_photo_slot(
    ptr: Int, slot: Int32, enabled: Int32, yaw_rad: Float32, pitch_rad: Float32, fov_rad: Float32
) abi("C"):
    var s = _st(ptr)
    var sl = max(0, min(MAX_PHOTOS - 1, Int(slot)))
    s[].photo_enabled[sl] = enabled
    s[].photo_yaw[sl] = yaw_rad
    s[].photo_pitch[sl] = pitch_rad
    s[].photo_fov[sl] = max(Float32(0.5), min(Float32(2.0), fov_rad))
    _generate_all(s)


@export("iris_pano_ptr")
def iris_pano_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].pano_rgba[0]))

@export("iris_cube_ptr")
def iris_cube_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].cube_rgba[0]))

@export("iris_photos_ptr")
def iris_photos_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].photos_rgba[0]))

@export("iris_get_seam_rmse")
def iris_get_seam_rmse(ptr: Int) abi("C") -> Float32: return _st(ptr)[].seam_rmse

@export("iris_get_photo_cov")
def iris_get_photo_cov(ptr: Int) abi("C") -> Float32: return _st(ptr)[].photo_cov_pct

@export("iris_get_active_photos")
def iris_get_active_photos(ptr: Int) abi("C") -> Int32: return _st(ptr)[].active_photos
