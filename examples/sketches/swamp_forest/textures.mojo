"""Pure-Mojo 1.2 Procedural PBR Textures & Sunset Swamp Lagoon HDR Probe (`examples/sketches/swamp_forest/textures.mojo`).

Synthesizes 100% procedural GPU-uploaded `TexCanvas` maps (albedo + normal + ORM) and
a golden-amber backlit swamp sunset Radiance `.hdr` environment map:
  - Furrowed dark swamp cypress bark & weathered jagged stump wood
  - Dark reflective tannin lagoon water with strong capillary ripple normals
  - Tattered hanging Spanish moss curtains (feathered alpha-blend strands)
  - Lacy feathery cypress canopy foliage sprays (alpha-feathered leaf clusters)
  - Wispy backlit feathery marsh grass plumes (alpha-feathered stalks)
  - Layered low-lying golden-white lagoon ground mist & volumetric sun god-ray shafts
"""
from std.collections import List
from std.math import abs, cos, exp, floor, log2, max, min, sin, sqrt
from flint.core.math import Vec3
from flint.platform.os import file_size, write_file_durable
from flint.procedural.noise import fbm2d
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D, StageMaterial


comptime _PI: Float32 = 3.14159265359
comptime _TAU: Float32 = 6.28318530718


@always_inline
def hash2d(ix: Int, iy: Int) -> Float32:
    var h = UInt32(ix * 374761393 + iy * 668265263) ^ UInt32(0x9E3779B9)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _u8(v: Float32) -> Int:
    return Int(_clamp01(v) * Float32(255.0) + Float32(0.5))


@always_inline
def _argb(r: Float32, g: Float32, b: Float32, a: Float32 = 1.0) -> UInt32:
    return (
        (UInt32(_u8(a)) << UInt32(24))
        | (UInt32(_u8(r)) << UInt32(16))
        | (UInt32(_u8(g)) << UInt32(8))
        | UInt32(_u8(b))
    )


def _append_str(mut buf: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])


def _append_rgbe(mut buf: List[UInt8], r: Float32, g: Float32, b: Float32):
    var v = max(r, max(g, b))
    if v < Float32(1e-32):
        buf.append(0); buf.append(0); buf.append(0); buf.append(0)
        return
    var e = Int(floor(log2(v))) + 1
    var scale = Float32(256.0) / (Float32(2.0) ** Float32(e))
    buf.append(UInt8(max(0, min(255, Int(r * scale)))))
    buf.append(UInt8(max(0, min(255, Int(g * scale)))))
    buf.append(UInt8(max(0, min(255, Int(b * scale)))))
    buf.append(UInt8(max(0, min(255, e + 128))))


def ensure_swamp_sunset_hdr_probe(path: String) -> Bool:
    """Synthesizes a rich dark-sepia golden-sunset Radiance `.hdr` probe (keeps water dark & moody!)."""
    comptime W = 256
    comptime H = 128
    var out = List[UInt8](capacity=W * H * 4 + 128)
    _append_str(out, "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 128 +X 256\n")

    var sun_dir = Vec3(0.22, 0.20, -0.954).normalized()

    for y in range(H):
        var v = (Float32(y) + Float32(0.5)) / Float32(H)
        var theta = v * _PI
        var sin_t = sin(theta)
        var cos_t = cos(theta)
        for x in range(W):
            var u = (Float32(x) + Float32(0.5)) / Float32(W)
            var phi = (u - Float32(0.5)) * _TAU
            var dir = Vec3(sin_t * cos(phi), cos_t, sin_t * sin(phi)).normalized()
            var elev = max(Float32(0.0), dir.y)
            var sdot = max(Float32(0.0), dir.dot(sun_dir))

            var r: Float32
            var g: Float32
            var b: Float32
            if dir.y >= Float32(0.0):
                # Keep ambient hemisphere moody sepia-brown so dark trees & water never wash out!
                var h_t = _clamp01(elev * Float32(3.0))
                r = Float32(0.46) * (Float32(1.0) - h_t) + Float32(0.16) * h_t
                g = Float32(0.36) * (Float32(1.0) - h_t) + Float32(0.13) * h_t
                b = Float32(0.24) * (Float32(1.0) - h_t) + Float32(0.09) * h_t
                var mie = sdot * sdot * sdot * sdot * sdot
                var corona = mie * mie * mie
                var disk = _clamp01((sdot - Float32(0.992)) * Float32(160.0))
                r += mie * Float32(0.9) + corona * Float32(3.2) + disk * Float32(18.0)
                g += mie * Float32(0.68) + corona * Float32(2.4) + disk * Float32(14.5)
                b += mie * Float32(0.36) + corona * Float32(1.3) + disk * Float32(9.2)
            else:
                r = Float32(0.04)
                g = Float32(0.032)
                b = Float32(0.022)
            _append_rgbe(out, r, g, b)
    return write_file_durable(path, out)


def _upload_pbr(
    mut stage: Stage3D,
    albedo: TexCanvas,
    normal: TexCanvas,
    orm: TexCanvas,
    roughness: Float32,
    metallic: Float32 = 0.0,
    double_sided: Bool = False,
    alpha_blend: Bool = False,
) -> StageMaterial:
    var mat = mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=roughness,
        metallic=metallic,
        albedo_tex=albedo.upload_albedo(stage),
        normal_tex=normal.upload_normal(stage),
        orm_tex=orm.upload_orm(stage),
    )
    if double_sided:
        mat.asset.flags |= MAT_FLAG_DOUBLE_SIDED
    if alpha_blend:
        mat.asset.flags |= MAT_FLAG_ALPHA_BLEND
    return mat^


def _bake_cypress_bark(mut stage: Stage3D) -> StageMaterial:
    comptime N = 256
    var alb = TexCanvas(N, N, 0xFF28211A)
    var orm = TexCanvas(N, N, 0xFFE8E200)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            var warp = fbm2d(u * Float32(4.0), v * Float32(3.0), octaves=3) * Float32(0.08)
            var furrow = sin((u + warp) * _TAU * Float32(14.0)) * Float32(0.5) + Float32(0.5)
            var grain = fbm2d(u * Float32(18.0), v * Float32(6.0), octaves=4)
            var moss = _clamp01((fbm2d(u * Float32(7.0) + Float32(4.1), v * Float32(7.0) - Float32(2.3), octaves=3) - Float32(0.58)) * Float32(3.5))
            var h = _clamp01(furrow * Float32(0.52) + grain * Float32(0.48))
            var base_r = Float32(0.09) + h * Float32(0.13)
            var base_g = Float32(0.075) + h * Float32(0.105)
            var base_b = Float32(0.058) + h * Float32(0.075)
            var r = base_r * (Float32(1.0) - moss * Float32(0.42)) + Float32(0.16) * moss * Float32(0.42)
            var g = base_g * (Float32(1.0) - moss * Float32(0.42)) + Float32(0.20) * moss * Float32(0.42)
            var b = base_b * (Float32(1.0) - moss * Float32(0.42)) + Float32(0.10) * moss * Float32(0.42)
            var idx = y * N + x
            alb.pixels[idx] = _argb(r, g, b)
            alb.heights[idx] = h
            var ao = Float32(0.45) + h * Float32(0.55)
            var rough = _clamp01(Float32(0.84) + (Float32(1.0) - h) * Float32(0.14))
            orm.pixels[idx] = _argb(ao, rough, Float32(0.0))
    var norm = alb.height_to_normal(Float32(5.2))
    return _upload_pbr(stage, alb, norm, orm, Float32(0.92), Float32(0.0))


def _bake_lagoon_water(mut stage: Stage3D) -> StageMaterial:
    """Dark translucent tannin swamp water with crisp horizontal capillary wave ripples."""
    comptime N = 256
    var alb = TexCanvas(N, N, 0x600D0A07)
    var orm = TexCanvas(N, N, 0xFFFF3600)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            # Strong horizontal-dominant ripples that break the sunset shimmer into sparkling bars
            var w1 = sin(v * _TAU * Float32(14.0) + sin(u * _TAU * Float32(3.0)) * Float32(1.2))
            var w2 = sin(v * _TAU * Float32(28.0) - u * _TAU * Float32(5.0)) * Float32(0.55)
            var w3 = (fbm2d(u * Float32(8.0), v * Float32(18.0), octaves=3) - Float32(0.5)) * Float32(0.7)
            var h = _clamp01(Float32(0.5) + (w1 + w2 + w3) * Float32(0.24))
            var idx = y * N + x
            # Low alpha (0.38) + very dark tannin color so mirrored tree silhouettes read rich & dark underneath!
            alb.pixels[idx] = _argb(Float32(0.045), Float32(0.036), Float32(0.025), Float32(0.38))
            alb.heights[idx] = h
            var rough = Float32(0.18) + abs(w2) * Float32(0.12)
            orm.pixels[idx] = _argb(Float32(1.0), rough, Float32(0.0))
    var norm = alb.height_to_normal(Float32(4.2))
    return _upload_pbr(stage, alb, norm, orm, Float32(0.20), Float32(0.0), True, True)


def _bake_spanish_moss(mut stage: Stage3D) -> StageMaterial:
    """Feathered tattered curtains of hanging Spanish moss."""
    comptime N = 256
    var alb = TexCanvas(N, N, 0x00464234)
    var orm = TexCanvas(N, N, 0xFFD0E800)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            var sway_u = u + sin(v * _PI * Float32(2.8) + u * Float32(6.0)) * Float32(0.035)
            var strands = sin(sway_u * _TAU * Float32(10.0)) * Float32(0.5) + Float32(0.5)
            var fine = fbm2d(sway_u * Float32(22.0), v * Float32(8.0), octaves=4)
            var len_var = Float32(0.45) + fbm2d(sway_u * Float32(5.0) + Float32(3.1), Float32(1.7), octaves=2) * Float32(0.52)
            var v_fade = _clamp01((len_var - v) * Float32(3.5)) * _clamp01(v * Float32(8.0))
            var edge_x = _clamp01(min(u, Float32(1.0) - u) * Float32(6.0))
            var alpha = _clamp01((strands * Float32(0.65) + fine * Float32(0.65) - Float32(0.30)) * Float32(2.3)) * v_fade * edge_x
            var lum = Float32(0.24) + fine * Float32(0.22) + (Float32(1.0) - v) * Float32(0.05)
            var idx = y * N + x
            alb.pixels[idx] = _argb(lum * Float32(0.95), lum * Float32(0.90), lum * Float32(0.68), alpha * Float32(0.84))
            alb.heights[idx] = alpha
            orm.pixels[idx] = _argb(Float32(0.8), Float32(0.92), Float32(0.0))
    var norm = alb.height_to_normal(Float32(1.4))
    return _upload_pbr(stage, alb, norm, orm, Float32(0.92), Float32(0.0), True, True)


def _bake_cypress_foliage_card(mut stage: Stage3D) -> StageMaterial:
    """Lacy backlit feathery cypress leaf spray card (alpha-blended cluster of delicate needles)."""
    comptime N = 256
    var alb = TexCanvas(N, N, 0x00242818)
    var orm = TexCanvas(N, N, 0xFFD0CC00)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            var dx = (u - Float32(0.5)) * Float32(2.0)
            var dy = (v - Float32(0.5)) * Float32(2.0)
            var r = sqrt(dx * dx + dy * dy)
            var n1 = fbm2d(u * Float32(14.0) + Float32(2.1), v * Float32(14.0) + Float32(1.7), octaves=4)
            var n2 = fbm2d(u * Float32(32.0), v * Float32(32.0), octaves=3)
            var lacy = _clamp01((Float32(0.86) - r + (n1 - Float32(0.45)) * Float32(0.65) + (n2 - Float32(0.5)) * Float32(0.35)) * Float32(3.6))
            var lum = Float32(0.14) + n1 * Float32(0.16) + (Float32(1.0) - r) * Float32(0.05)
            var idx = y * N + x
            alb.pixels[idx] = _argb(lum * Float32(1.02), lum * Float32(1.06), lum * Float32(0.62), lacy * Float32(0.92))
            alb.heights[idx] = lacy
            orm.pixels[idx] = _argb(Float32(0.75), Float32(0.78), Float32(0.0))
    var norm = alb.height_to_normal(Float32(1.5))
    var mat = _upload_pbr(stage, alb, norm, orm, Float32(0.78), Float32(0.0), True, True)
    mat.asset.emissive = Vec3(0.045, 0.038, 0.015)
    return mat^


def _bake_marsh_plume(mut stage: Stage3D) -> StageMaterial:
    """Alpha-feathered silky golden backlit marsh grass plume."""
    comptime N = 128
    var alb = TexCanvas(N, N, 0x008A7448)
    var orm = TexCanvas(N, N, 0xFFE8E000)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            var dx = abs(u - Float32(0.5)) * Float32(2.0)
            var taper = sin(v * _PI)
            var hair = fbm2d(u * Float32(18.0), v * Float32(26.0), octaves=3)
            var a = _clamp01((taper * Float32(0.85) - dx + (hair - Float32(0.45)) * Float32(0.55)) * Float32(2.8))
            var idx = y * N + x
            alb.pixels[idx] = _argb(Float32(0.54) + hair * Float32(0.24), Float32(0.44) + hair * Float32(0.20), Float32(0.26) + hair * Float32(0.14), a * Float32(0.86))
            alb.heights[idx] = a
            orm.pixels[idx] = _argb(Float32(0.9), Float32(0.88), Float32(0.0))
    var norm = alb.height_to_normal(Float32(0.8))
    var mat = _upload_pbr(stage, alb, norm, orm, Float32(0.88), Float32(0.0), True, True)
    mat.asset.emissive = Vec3(0.14, 0.10, 0.04)
    return mat^


def _bake_mist_wisp(mut stage: Stage3D) -> StageMaterial:
    """Soft golden-cream feathered mist cloud card for low-lying lagoon ground fog."""
    comptime N = 128
    var alb = TexCanvas(N, N, 0x00E8CFA8)
    var orm = TexCanvas(N, N, 0xFFFFF800)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            var dx = (u - Float32(0.5)) * Float32(2.0)
            var dy = (v - Float32(0.5)) * Float32(2.0)
            var r2 = dx * dx + dy * dy
            var radial = exp(-r2 * Float32(3.2)) * _clamp01((Float32(1.0) - r2) * Float32(2.0))
            var wisp = fbm2d(u * Float32(4.0) + Float32(1.3), v * Float32(3.0) + Float32(2.1), octaves=4)
            var a = _clamp01(radial * (Float32(0.42) + wisp * Float32(0.75))) * Float32(0.22)
            var idx = y * N + x
            alb.pixels[idx] = _argb(Float32(0.92), Float32(0.80), Float32(0.62), a)
            alb.heights[idx] = a
            orm.pixels[idx] = _argb(Float32(1.0), Float32(0.98), Float32(0.0))
    var norm = alb.height_to_normal(Float32(0.2))
    var mat = _upload_pbr(stage, alb, norm, orm, Float32(0.98), Float32(0.0), True, True)
    mat.asset.emissive = Vec3(0.42, 0.34, 0.22)
    return mat^


def _bake_godray_shaft(mut stage: Stage3D) -> StageMaterial:
    """Soft feathered volumetric sun god-ray shaft texture."""
    comptime N = 128
    var alb = TexCanvas(N, N, 0x00FFE4B2)
    var orm = TexCanvas(N, N, 0xFFFFF800)
    for y in range(N):
        var v = Float32(y) / Float32(N)
        for x in range(N):
            var u = Float32(x) / Float32(N)
            var dx = abs(u - Float32(0.5)) * Float32(2.0)
            var beam = exp(-dx * dx * Float32(6.0)) * _clamp01((Float32(1.0) - dx) * Float32(2.5))
            var streaks = Float32(0.72) + Float32(0.28) * sin(u * _TAU * Float32(5.0))
            var v_fade = _clamp01(v * Float32(4.0)) * _clamp01((Float32(1.0) - v) * Float32(1.8))
            var a = _clamp01(beam * streaks * v_fade) * Float32(0.15)
            var idx = y * N + x
            alb.pixels[idx] = _argb(Float32(1.0), Float32(0.86), Float32(0.60), a)
            alb.heights[idx] = a
            orm.pixels[idx] = _argb(Float32(1.0), Float32(0.98), Float32(0.0))
    var norm = alb.height_to_normal(Float32(0.1))
    var mat = _upload_pbr(stage, alb, norm, orm, Float32(0.98), Float32(0.0), True, True)
    mat.asset.emissive = Vec3(0.78, 0.62, 0.34)
    return mat^


struct SwampMaterials(Copyable, Movable):
    var cypress_bark: StageMaterial
    var stump_wood: StageMaterial
    var lagoon_water: StageMaterial
    var spanish_moss: StageMaterial
    var reed_blade: StageMaterial
    var cattail_head: StageMaterial
    var marsh_plume: StageMaterial
    var lily_pad: StageMaterial
    var canopy_leaves: StageMaterial
    var mist_wisp: StageMaterial
    var godray_shaft: StageMaterial

    def __init__(out self, mut stage: Stage3D):
        self.cypress_bark = _bake_cypress_bark(stage)
        self.stump_wood = mat_pbr(Vec3(0.12, 0.10, 0.08), roughness=Float32(0.92), metallic=Float32(0.0))
        self.lagoon_water = _bake_lagoon_water(stage)
        self.spanish_moss = _bake_spanish_moss(stage)
        self.reed_blade = mat_pbr(Vec3(0.18, 0.23, 0.10), roughness=Float32(0.62), metallic=Float32(0.0))
        self.reed_blade.asset.flags |= MAT_FLAG_DOUBLE_SIDED
        self.reed_blade.asset.emissive = Vec3(0.045, 0.042, 0.015)
        self.cattail_head = mat_pbr(Vec3(0.11, 0.07, 0.045), roughness=Float32(0.95), metallic=Float32(0.0))
        self.marsh_plume = _bake_marsh_plume(stage)
        self.lily_pad = mat_pbr(Vec3(0.16, 0.21, 0.10), roughness=Float32(0.36), metallic=Float32(0.0))
        self.lily_pad.asset.flags |= MAT_FLAG_DOUBLE_SIDED
        self.canopy_leaves = _bake_cypress_foliage_card(stage)
        self.mist_wisp = _bake_mist_wisp(stage)
        self.godray_shaft = _bake_godray_shaft(stage)
