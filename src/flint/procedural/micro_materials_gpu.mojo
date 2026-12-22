"""Flint Procedural Micro-Materials — 24-Material Catalog & Native MAX 26.8 GPU PBR Baker (`flint.procedural.micro_materials_gpu`).

Inspired by `gokayfem/glsl-studies` (MIT License), expanded to 24 exact-periodic seamless PBR
materials baked directly on NVIDIA/AMD GPUs via MAX 26.8 `max.gpu` (`1024x1024` 8-channel PBR
output: `albedo_rgb`, `normal_xyz`, `roughness`, `metallic` + Toksvig Specular AA & height).
"""

from std.collections import List
from std.math import abs, cos, exp, floor, max, min, sin, sqrt
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from flint.platform.max_context import try_create_max_context

comptime MP = Pointer[Float32, MutAnyOrigin]
comptime MICRO_GPU_BLK: Int = 256
comptime MICRO_MAT_COUNT: Int = 24
comptime TAU: Float32 = 6.283185307179586


@always_inline
def _mdptr(buf: DeviceBuffer[DType.float32]) -> MP:
    return MP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _mhptr(buf: HostBuffer[DType.float32]) -> MP:
    return MP(unsafe_from_address=Int(buf.unsafe_ptr()))


@fieldwise_init
struct MicroMaterialInfo(Copyable, Movable):
    var id: Int32
    var slug: String
    var title: String
    var category: String


def list_micro_materials_24() -> List[MicroMaterialInfo]:
    """Return the full 24-material exact-periodic procedural microstructure PBR catalog."""
    var out = List[MicroMaterialInfo]()
    out.append(MicroMaterialInfo(0,  "thinfilm_iridescent",   "Thin-Film Iridescence",    "optics"))
    out.append(MicroMaterialInfo(1,  "damascus_steel",        "Damascus Folded Steel",    "metals"))
    out.append(MicroMaterialInfo(2,  "woven_brocade",         "Woven Gold Brocade",       "textiles"))
    out.append(MicroMaterialInfo(3,  "end_grain_oak",         "End-Grain Oak Timber",     "wood"))
    out.append(MicroMaterialInfo(4,  "pebbled_leather",       "Pebbled Saddle Leather",   "materials"))
    out.append(MicroMaterialInfo(5,  "honeycomb_wax",         "Honeycomb Beeswax",        "animal"))
    out.append(MicroMaterialInfo(6,  "dendritic_frost",       "Dendritic Ice Frost",      "ice"))
    out.append(MicroMaterialInfo(7,  "precious_opal",         "Precious Fire Opal",       "minerals"))
    out.append(MicroMaterialInfo(8,  "celadon_crackle",       "Song Celadon Crackle",     "ceramics"))
    out.append(MicroMaterialInfo(9,  "hammered_copper",       "Hammered Patina Copper",   "metals"))
    out.append(MicroMaterialInfo(10, "weathered_cedar",       "Weathered Cedar Deck",     "construction"))
    out.append(MicroMaterialInfo(11, "travertine_stone",      "Honed Travertine Stone",   "construction"))
    out.append(MicroMaterialInfo(12, "terrazzo_marble",       "Terrazzo Marble Chips",    "construction"))
    out.append(MicroMaterialInfo(13, "linen_boucle",          "Woven Linen Boucle",       "textiles"))
    out.append(MicroMaterialInfo(14, "brushed_titanium",      "Brushed Titanium",         "metals"))
    out.append(MicroMaterialInfo(15, "board_formed_concrete", "Board-Formed Concrete",    "construction"))
    out.append(MicroMaterialInfo(16, "terracotta_tile",       "Terracotta Roof Shingles", "ceramics"))
    out.append(MicroMaterialInfo(17, "verdigris_bronze",      "Verdigris Aged Bronze",    "wear"))
    out.append(MicroMaterialInfo(18, "mossy_granite",         "Mossy Wet Granite",        "terrain"))
    out.append(MicroMaterialInfo(19, "silver_birch_bark",     "Silver Birch Bark",        "plants"))
    out.append(MicroMaterialInfo(20, "leaf_venation",         "Subsurface Leaf Venation", "leaves"))
    out.append(MicroMaterialInfo(21, "woven_rattan",          "Basket-Weave Rattan",      "fibres"))
    out.append(MicroMaterialInfo(22, "glacial_strata",        "Compressed Glacial Ice",   "ice"))
    out.append(MicroMaterialInfo(23, "carbon_twill",          "Carbon Fiber 2x2 Twill",   "metals"))
    return out^


@always_inline
def _periodic_hash(ix: Int32, iy: Int32, period: Int32) -> Float32:
    var wx = ((ix % period) + period) % period
    var wy = ((iy % period) + period) % period
    var h = UInt32(wx) * UInt32(374761393) + UInt32(wy) * UInt32(668265263) + UInt32(0x9E3779B9)
    h = (h ^ (h >> 13)) * UInt32(1274126177)
    h = h ^ (h >> 16)
    return Float32(h & UInt32(0xFFFFFF)) / Float32(16777215.0)


@always_inline
def _pnoise(u: Float32, v: Float32, period: Int32) -> Float32:
    """Exact-periodic 2D value noise wrapping with 0.0 seam error on [0, 1)^2."""
    var x = u * Float32(period) + Float32(1e-5)
    var y = v * Float32(period) + Float32(1e-5)
    var ix = Int32(floor(x))
    var iy = Int32(floor(y))
    var fx = x - Float32(ix)
    var fy = y - Float32(iy)
    var sx = fx * fx * (Float32(3.0) - Float32(2.0) * fx)
    var sy = fy * fy * (Float32(3.0) - Float32(2.0) * fy)
    var a = _periodic_hash(ix, iy, period)
    var b = _periodic_hash(ix + 1, iy, period)
    var c = _periodic_hash(ix, iy + 1, period)
    var d = _periodic_hash(ix + 1, iy + 1, period)
    var top = a + (b - a) * sx
    var bot = c + (d - c) * sx
    return top + (bot - top) * sy


@always_inline
def _pfbm(u: Float32, v: Float32, base_p: Int32) -> Float32:
    var n0 = _pnoise(u, v, base_p)
    var n1 = _pnoise(u, v, base_p * 2)
    var n2 = _pnoise(u, v, base_p * 4)
    return n0 * Float32(0.5714) + n1 * Float32(0.2857) + n2 * Float32(0.1429)


@always_inline
def _pvoronoi(u: Float32, v: Float32, period: Int32) -> Tuple[Float32, Float32, Float32]:
    """Exact-periodic 2D Voronoi returning `(d1, d2 - d1 edge_dist, cell_id)`."""
    var x = u * Float32(period) + Float32(1e-5)
    var y = v * Float32(period) + Float32(1e-5)
    var ix = Int32(floor(x))
    var iy = Int32(floor(y))
    var d1: Float32 = 10.0
    var d2: Float32 = 10.0
    var cid: Float32 = 0.0
    for oy in range(-1, 2):
        for ox in range(-1, 2):
            var cx = ix + Int32(ox)
            var cy = iy + Int32(oy)
            var jx = Float32(cx) + Float32(0.15) + Float32(0.70) * _periodic_hash(cx, cy, period)
            var jy = Float32(cy) + Float32(0.15) + Float32(0.70) * _periodic_hash(cx + 19, cy + 37, period)
            var dx = jx - x
            var dy = jy - y
            var d = sqrt(dx * dx + dy * dy)
            if d < d1:
                d2 = d1
                d1 = d
                cid = _periodic_hash(cx + 7, cy + 13, period)
            elif d < d2:
                d2 = d
    return (d1, d2 - d1, cid)


@always_inline
def _eval_material_sample(
    mat_id: Int32, u: Float32, v: Float32
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32]:
    """Evaluate exact-periodic material `(albedo_r, g, b, roughness, metallic, height)` at `(u, v) in [0, 1)^2`."""
    var f1 = _pfbm(u, v, 8)
    var f2 = _pfbm(u + Float32(0.37), v + Float32(0.61), 16)
    var r: Float32; var g: Float32; var b: Float32
    var rough: Float32; var met: Float32 = 0.0; var h: Float32

    if mat_id == 0:  # Thin-film iridescence (Airy spectral phase)
        var ph = (Float32(2.6) + Float32(3.8) * f1) * Float32(2.4)
        r = Float32(0.5) + Float32(0.48) * cos(ph)
        g = Float32(0.5) + Float32(0.48) * cos(ph + Float32(2.094))
        b = Float32(0.5) + Float32(0.48) * cos(ph + Float32(4.188))
        rough = Float32(0.10) + Float32(0.08) * f2
        met = Float32(0.85)
        h = f1 * Float32(0.35)
    elif mat_id == 1:  # Damascus folded steel
        var warp = sin(TAU * (u * Float32(6.0) + f1 * Float32(2.4))) * cos(TAU * (v * Float32(3.0) - f2 * Float32(1.4)))
        var band = Float32(0.5) + Float32(0.5) * sin(warp * Float32(12.0) + TAU * u * Float32(10.0))
        var tone = Float32(0.28) + Float32(0.56) * band
        r = tone * Float32(0.96); g = tone * Float32(0.98); b = tone * Float32(1.03)
        rough = Float32(0.22) + Float32(0.24) * (Float32(1.0) - band)
        met = Float32(0.96)
        h = Float32(0.3) + Float32(0.4) * band
    elif mat_id == 2:  # Woven gold brocade
        var wx = sin(TAU * u * Float32(24.0))
        var wy = sin(TAU * v * Float32(24.0))
        var over = Float32(1.0) if (wx * wy > 0.0) else Float32(0.0)
        var pat = Float32(0.5) + Float32(0.5) * sin(TAU * (u * Float32(2.0) + v * Float32(2.0))) * cos(TAU * (u * Float32(2.0) - v * Float32(2.0)))
        var gold = over * pat
        r = Float32(0.42) + Float32(0.48) * gold
        g = Float32(0.11) + Float32(0.58) * gold
        b = Float32(0.14) + Float32(0.14) * gold
        rough = Float32(0.76) - Float32(0.34) * gold
        met = Float32(0.55) * gold
        h = Float32(0.5) + Float32(0.35) * abs(wx) * over + Float32(0.25) * abs(wy) * (Float32(1.0) - over)
    elif mat_id == 3:  # End-grain oak timber
        var du = u - Float32(0.5); var dv = v - Float32(0.5)
        var rad = sqrt(du * du + dv * dv) * Float32(18.0) + f1 * Float32(2.2)
        var ring = Float32(0.5) + Float32(0.5) * sin(rad * TAU)
        r = Float32(0.46) + Float32(0.26) * ring
        g = Float32(0.31) + Float32(0.20) * ring
        b = Float32(0.17) + Float32(0.13) * ring
        rough = Float32(0.44) + Float32(0.22) * (Float32(1.0) - ring)
        h = Float32(0.4) + Float32(0.45) * ring
    elif mat_id == 4:  # Pebbled saddle leather
        var vor = _pvoronoi(u, v, 14)
        var dome = max(Float32(0.0), Float32(1.0) - vor[0] * Float32(1.15))
        var crease = min(Float32(1.0), vor[1] * Float32(6.5))
        var tone = Float32(0.55) + Float32(0.45) * crease
        r = Float32(0.38) * tone; g = Float32(0.22) * tone; b = Float32(0.14) * tone
        rough = Float32(0.38) + Float32(0.35) * (Float32(1.0) - crease)
        h = dome * crease
    elif mat_id == 5:  # Honeycomb beeswax
        var vor = _pvoronoi(u, v, 10)
        var wall = Float32(1.0) - min(Float32(1.0), vor[1] * Float32(7.0))
        r = Float32(0.86) + Float32(0.12) * wall
        g = Float32(0.62) + Float32(0.18) * wall
        b = Float32(0.16) + Float32(0.14) * wall
        rough = Float32(0.34) + Float32(0.25) * wall
        h = Float32(0.25) + Float32(0.75) * wall
    elif mat_id == 6:  # Dendritic ice frost
        var vor = _pvoronoi(u, v, 12)
        var crystal = exp(-vor[1] * Float32(8.0)) * (Float32(0.6) + Float32(0.4) * f2)
        r = Float32(0.68) + Float32(0.30) * crystal
        g = Float32(0.84) + Float32(0.15) * crystal
        b = Float32(0.94) + Float32(0.06) * crystal
        rough = Float32(0.14) + Float32(0.38) * crystal
        h = Float32(0.2) + Float32(0.8) * crystal
    elif mat_id == 7:  # Precious fire opal
        var vor = _pvoronoi(u, v, 11)
        var ph = vor[2] * TAU + f1 * Float32(2.5)
        var flash = max(Float32(0.0), Float32(1.0) - vor[0] * Float32(1.1))
        r = Float32(0.22) + Float32(0.74) * flash * (Float32(0.5) + Float32(0.5) * cos(ph))
        g = Float32(0.26) + Float32(0.70) * flash * (Float32(0.5) + Float32(0.5) * cos(ph + Float32(2.1)))
        b = Float32(0.34) + Float32(0.64) * flash * (Float32(0.5) + Float32(0.5) * cos(ph + Float32(4.2)))
        rough = Float32(0.08) + Float32(0.08) * f2
        h = Float32(0.5) + Float32(0.18) * flash
    elif mat_id == 8:  # Song celadon crackle ceramic
        var vor = _pvoronoi(u, v, 9)
        var crack = exp(-vor[1] * Float32(28.0))
        r = Float32(0.62) * (Float32(1.0) - Float32(0.55) * crack) + Float32(0.05) * f1
        g = Float32(0.75) * (Float32(1.0) - Float32(0.52) * crack) + Float32(0.05) * f1
        b = Float32(0.69) * (Float32(1.0) - Float32(0.50) * crack) + Float32(0.04) * f1
        rough = Float32(0.11) + Float32(0.55) * crack
        h = Float32(0.8) - Float32(0.65) * crack
    elif mat_id == 9:  # Hammered patina copper
        var vor = _pvoronoi(u, v, 10)
        var dimple = vor[0] * vor[0]
        var pat = max(Float32(0.0), Float32(1.0) - vor[1] * Float32(5.0)) * f1
        r = Float32(0.86) * (Float32(1.0) - Float32(0.55) * pat)
        g = Float32(0.46) + Float32(0.24) * pat
        b = Float32(0.32) + Float32(0.32) * pat
        rough = Float32(0.24) + Float32(0.48) * pat
        met = Float32(0.95) - Float32(0.65) * pat
        h = Float32(0.3) + Float32(0.6) * dimple
    elif mat_id == 10:  # Weathered cedar deck
        var u6 = u * Float32(6.0) + Float32(1e-5)
        var plank = floor(u6)
        var fx = u6 - plank
        var gap = Float32(0.0) if (fx < Float32(0.05) or fx > Float32(0.95)) else Float32(1.0)
        var grain = Float32(0.5) + Float32(0.5) * sin(TAU * (u * Float32(24.0) + f1 * Float32(2.0)))
        var tone = (Float32(0.78) + Float32(0.25) * grain) * gap
        r = Float32(0.56) * tone; g = Float32(0.45) * tone; b = Float32(0.35) * tone
        rough = Float32(0.32) + Float32(0.40) * f2
        h = gap * (Float32(0.65) + Float32(0.25) * grain)
    elif mat_id == 11:  # Honed travertine stone
        var band = Float32(0.5) + Float32(0.5) * sin(TAU * (v * Float32(5.0) + f1 * Float32(1.2)))
        var pore = Float32(0.0) if (f2 < Float32(0.28)) else Float32(1.0)
        var t = (Float32(0.80) + Float32(0.16) * band) * (Float32(0.72) + Float32(0.28) * pore)
        r = Float32(0.86) * t; g = Float32(0.80) * t; b = Float32(0.70) * t
        rough = Float32(0.38) + Float32(0.45) * (Float32(1.0) - pore)
        h = Float32(0.35) + Float32(0.55) * pore
    elif mat_id == 12:  # Terrazzo marble chips
        var vor = _pvoronoi(u, v, 12)
        var chip = Float32(1.0) if (vor[0] < Float32(0.34)) else Float32(0.0)
        var cid = vor[2]
        var cr = Float32(0.78) if cid < Float32(0.33) else (Float32(0.28) if cid < Float32(0.66) else Float32(0.84))
        var cg = Float32(0.42) if cid < Float32(0.33) else (Float32(0.46) if cid < Float32(0.66) else Float32(0.72))
        var cb = Float32(0.34) if cid < Float32(0.33) else (Float32(0.50) if cid < Float32(0.66) else Float32(0.46))
        r = Float32(0.86) * (Float32(1.0) - chip) + cr * chip
        g = Float32(0.85) * (Float32(1.0) - chip) + cg * chip
        b = Float32(0.82) * (Float32(1.0) - chip) + cb * chip
        rough = Float32(0.42) - Float32(0.24) * chip
        h = Float32(0.5) + Float32(0.12) * chip
    elif mat_id == 13:  # Woven linen boucle
        var wx = Float32(0.5) + Float32(0.5) * sin(TAU * u * Float32(32.0))
        var wy = Float32(0.5) + Float32(0.5) * sin(TAU * v * Float32(32.0))
        var wv = Float32(0.82) + Float32(0.18) * (wx * wy)
        r = Float32(0.88) * wv; g = Float32(0.85) * wv; b = Float32(0.79) * wv
        rough = Float32(0.90)
        h = Float32(0.3) + Float32(0.5) * wx * wy
    elif mat_id == 14:  # Brushed titanium
        var strk = _pnoise(u, v * Float32(1.0), 32)
        var tone = Float32(0.64) + Float32(0.18) * strk
        r = tone * Float32(0.96); g = tone * Float32(0.98); b = tone * Float32(1.02)
        rough = Float32(0.24) + Float32(0.14) * strk
        met = Float32(0.96)
        h = Float32(0.45) + Float32(0.15) * strk
    elif mat_id == 15:  # Board-formed concrete
        var seam = Float32(0.75) if ((v * Float32(4.0) - floor(v * Float32(4.0))) < Float32(0.04)) else Float32(1.0)
        var t = (Float32(0.62) + Float32(0.22) * f1) * seam
        r = t; g = t * Float32(1.01); b = t * Float32(1.02)
        rough = Float32(0.78) - Float32(0.12) * f2
        h = seam * (Float32(0.5) + Float32(0.35) * f1)
    elif mat_id == 16:  # Terracotta roof shingles
        var fy = v * Float32(6.0) - floor(v * Float32(6.0))
        var fx = u * Float32(8.0) - floor(u * Float32(8.0))
        var barrel = Float32(0.82) + Float32(0.22) * sin(fx * Float32(3.1415926))
        var step_v = min(Float32(1.0), fy * Float32(5.0))
        r = Float32(0.66) * barrel * (Float32(0.72) + Float32(0.28) * step_v)
        g = Float32(0.31) * barrel * (Float32(0.72) + Float32(0.28) * step_v)
        b = Float32(0.22) * barrel * (Float32(0.72) + Float32(0.28) * step_v)
        rough = Float32(0.64)
        h = step_v * barrel * Float32(0.85)
    elif mat_id == 17:  # Verdigris aged bronze
        var ox = max(Float32(0.0), min(Float32(1.0), (f1 - Float32(0.38)) * Float32(2.6)))
        r = Float32(0.42) * (Float32(1.0) - ox) + Float32(0.22) * ox
        g = Float32(0.31) * (Float32(1.0) - ox) + Float32(0.62) * ox
        b = Float32(0.20) * (Float32(1.0) - ox) + Float32(0.54) * ox
        rough = Float32(0.32) + Float32(0.56) * ox
        met = Float32(0.92) * (Float32(1.0) - ox)
        h = Float32(0.4) + Float32(0.45) * ox
    elif mat_id == 18:  # Mossy wet granite
        var moss = max(Float32(0.0), min(Float32(1.0), (f1 - Float32(0.52)) * Float32(3.2)))
        var gran = Float32(0.30) + Float32(0.26) * f2
        r = gran * (Float32(1.0) - moss) + Float32(0.22) * moss
        g = gran * (Float32(1.0) - moss) + Float32(0.42) * moss
        b = gran * (Float32(1.0) - moss) + Float32(0.16) * moss
        rough = Float32(0.52) + Float32(0.38) * moss
        h = Float32(0.35) + Float32(0.55) * f1
    elif mat_id == 19:  # Silver birch bark
        var lent = Float32(1.0) if (_pnoise(u, v * Float32(1.0), 16) > Float32(0.78) and abs(sin(TAU * v * Float32(12.0))) > Float32(0.75)) else Float32(0.0)
        var t = Float32(0.86) * (Float32(1.0) - Float32(0.72) * lent) + Float32(0.08) * f1
        r = t; g = t * Float32(0.98); b = t * Float32(0.94)
        rough = Float32(0.74) + Float32(0.18) * lent
        h = Float32(0.7) - Float32(0.45) * lent
    elif mat_id == 20:  # Subsurface leaf venation
        var vor = _pvoronoi(u, v, 10)
        var vein = exp(-vor[1] * Float32(18.0))
        r = Float32(0.16) + Float32(0.26) * vein
        g = Float32(0.44) + Float32(0.28) * vein
        b = Float32(0.12) + Float32(0.10) * vein
        rough = Float32(0.42) - Float32(0.12) * vein
        h = Float32(0.35) + Float32(0.55) * vein
    elif mat_id == 21:  # Basket-weave rattan
        var gx = floor(u * Float32(8.0)); var gy = floor(v * Float32(8.0))
        var chk = Int32(gx + gy) % 2
        var fx = u * Float32(8.0) - gx; var fy = v * Float32(8.0) - gy
        var arch = sin(fx * Float32(3.1415926)) if chk == 0 else sin(fy * Float32(3.1415926))
        var tone = Float32(0.65) + Float32(0.35) * arch
        r = Float32(0.78) * tone; g = Float32(0.61) * tone; b = Float32(0.36) * tone
        rough = Float32(0.58)
        h = Float32(0.25) + Float32(0.70) * arch
    elif mat_id == 22:  # Compressed glacial strata
        var strata = Float32(0.5) + Float32(0.5) * sin(TAU * (v * Float32(7.0) + f1 * Float32(1.4)))
        r = Float32(0.26) + Float32(0.62) * strata
        g = Float32(0.66) + Float32(0.30) * strata
        b = Float32(0.88) + Float32(0.11) * strata
        rough = Float32(0.12) + Float32(0.24) * (Float32(1.0) - strata)
        h = Float32(0.4) + Float32(0.45) * strata
    else:  # 23: Carbon fiber 2x2 twill
        var ix = Int32(floor(u * Float32(16.0) + Float32(1e-5)))
        var iy = Int32(floor(v * Float32(16.0) + Float32(1e-5)))
        var diag = ((ix + iy) % 4 + 4) % 4
        var warp = Float32(1.0) if diag < 2 else Float32(0.0)
        var t = Float32(0.10) + Float32(0.12) * warp
        r = t; g = t * Float32(1.02); b = t * Float32(1.06)
        rough = Float32(0.24) + Float32(0.12) * warp
        met = Float32(0.35)
        h = Float32(0.45) + Float32(0.25) * warp

    return (
        max(Float32(0.0), min(Float32(1.0), r)),
        max(Float32(0.0), min(Float32(1.0), g)),
        max(Float32(0.0), min(Float32(1.0), b)),
        max(Float32(0.04), min(Float32(0.98), rough)),
        max(Float32(0.0), min(Float32(1.0), met)),
        max(Float32(0.0), min(Float32(1.0), h)),
    )


def _bake_micro_material_kernel(
    out_pbr: MP,  # [res * res * 8]: albedo_rgb, normal_xyz, roughness, metallic
    res_i: Int32,
    mat_id: Int32,
    bump_scale: Float32,
):
    """MAX 26.8 GPU kernel: exact-periodic seamless PBR + Sobel normal + Toksvig AA baker."""
    var tid = Int(global_idx.x)
    var res = Int(res_i)
    if tid >= res * res:
        return
    var iy = tid // res
    var ix = tid - iy * res
    var inv_r = Float32(1.0) / Float32(res)
    var u = Float32(ix) * inv_r
    var v = Float32(iy) * inv_r
    var s = _eval_material_sample(mat_id, u, v)

    # Periodic central-difference normal & Toksvig Specular AA roughness broadening
    var h_l = _eval_material_sample(mat_id, u - inv_r, v)[5]
    var h_r = _eval_material_sample(mat_id, u + inv_r, v)[5]
    var h_d = _eval_material_sample(mat_id, u, v - inv_r)[5]
    var h_u = _eval_material_sample(mat_id, u, v + inv_r)[5]
    var nx = (h_l - h_r) * bump_scale
    var ny = (h_d - h_u) * bump_scale
    var nz = Float32(1.0)
    var nl = sqrt(nx * nx + ny * ny + nz * nz)
    nx /= nl; ny /= nl; nz /= nl

    # Toksvig AA: widen roughness slightly proportional to local micro-slope variance
    var slope2 = nx * nx + ny * ny
    var rough_aa = min(Float32(0.98), sqrt(s[3] * s[3] + slope2 * Float32(0.18)))

    var o = tid * 8
    out_pbr.unsafe_offset(o + 0).unsafe_store(s[0])
    out_pbr.unsafe_offset(o + 1).unsafe_store(s[1])
    out_pbr.unsafe_offset(o + 2).unsafe_store(s[2])
    out_pbr.unsafe_offset(o + 3).unsafe_store(nx)
    out_pbr.unsafe_offset(o + 4).unsafe_store(ny)
    out_pbr.unsafe_offset(o + 5).unsafe_store(nz)
    out_pbr.unsafe_offset(o + 6).unsafe_store(rough_aa)
    out_pbr.unsafe_offset(o + 7).unsafe_store(s[4])


def bake_micro_material_cpu(mat_id: Int32, res: Int = 128, bump_scale: Float32 = 2.5) -> List[Float32]:
    """Deterministic Pure-Mojo CPU reference baker returning `[res*res*8]` PBR buffer."""
    var n = res * res
    var out = List[Float32](length=n * 8, fill=0.0)
    var inv_r = Float32(1.0) / Float32(res)
    for iy in range(res):
        var v = Float32(iy) * inv_r
        for ix in range(res):
            var u = Float32(ix) * inv_r
            var s = _eval_material_sample(mat_id, u, v)
            var h_l = _eval_material_sample(mat_id, u - inv_r, v)[5]
            var h_r = _eval_material_sample(mat_id, u + inv_r, v)[5]
            var h_d = _eval_material_sample(mat_id, u, v - inv_r)[5]
            var h_u = _eval_material_sample(mat_id, u, v + inv_r)[5]
            var nx = (h_l - h_r) * bump_scale
            var ny = (h_d - h_u) * bump_scale
            var nz = Float32(1.0)
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            nx /= nl; ny /= nl; nz /= nl
            var rough_aa = min(Float32(0.98), sqrt(s[3] * s[3] + (nx * nx + ny * ny) * Float32(0.18)))
            var o = (iy * res + ix) * 8
            out[o + 0] = s[0]; out[o + 1] = s[1]; out[o + 2] = s[2]
            out[o + 3] = nx;   out[o + 4] = ny;   out[o + 5] = nz
            out[o + 6] = rough_aa; out[o + 7] = s[4]
    return out^


def bake_micro_material_gpu(
    mat_id: Int32, res: Int = 512, bump_scale: Float32 = 2.5
) raises -> Tuple[Bool, List[Float32]]:
    """Bake an exact-periodic 8-channel PBR texture on NVIDIA/AMD MAX 26.8 GPU (CPU fallback)."""
    var opt = try_create_max_context()
    if not opt:
        return (False, bake_micro_material_cpu(mat_id, res, bump_scale))
    var c = opt.take()
    var n = res * res
    var total_f = n * 8
    var d_out = c.enqueue_create_buffer[DType.float32](total_f)
    var h_out = c.enqueue_create_host_buffer[DType.float32](total_f)
    var grid = (n + MICRO_GPU_BLK - 1) // MICRO_GPU_BLK
    c.enqueue_function[_bake_micro_material_kernel](
        _mdptr(d_out), Int32(res), mat_id, bump_scale,
        grid_dim=grid, block_dim=MICRO_GPU_BLK,
    )
    c.enqueue_copy(h_out, d_out)
    c.synchronize()
    var hp = _mhptr(h_out)
    var out = List[Float32](length=total_f, fill=0.0)
    for i in range(total_f):
        out[i] = hp.unsafe_offset(i).unsafe_load()
    return (True, out^)
