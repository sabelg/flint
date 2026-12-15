"""Physically-Grounded Exact-Periodic Microstructure PBR Synthesizers (`flint.procedural.micro_materials`).

100% Pure Mojo 1.2 adaptation of specialized surface studies from *gokayfem/glsl-studies*
(`materials/lib/`, `textiles/`, `metals/`, `minerals/`, MIT License), built on Flint's
exact-periodic toroidal noise and `bake_periodic_pbr_maps` (circular Sobel Normal, 8-azimuth
HBAO, curvature/cavity aux, and Kaplanyan/Toksvig Specular AA):
  1. `thinfilm_soap_iridescent` — spectral `2*n*d*cos(theta)` interference optics + swirling drainage
  2. `damascus_folded_steel`    — domain-warped forged carbon/nickel steel bands + etch roughness
  3. `woven_brocade_silk`       — jacquard warp/weft silk with gold weft thread & micro-fibre sheen
  4. `endgrain_oak_rings`       — concentric periodic growth rings, medullary rays & radial checks
  5. `pebbled_leather_grain`    — toroidal Worley pebble dome cells + crease roughness contrast
  6. `hexagonal_honeycomb`      — exact-periodic hexagonal wax cell walls & translucent amber cups
  7. `dendritic_frost_crystal`  — 6-fold angular branching ice needles + sparkling micro-facets
  8. `precious_opal_matrix`     — dark ironstone host studded with structural-color silica flashes
"""
from std.collections import List
from std.math import abs, atan2, cos, floor, max, min, sin, sqrt

from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.procedural.pbr_catalog import (
    GEN_HAMMERED_METAL,
    GEN_PLASTER_ORGANIC,
    GEN_VEINED_STONE,
    GEN_WOOD_PLANKS,
    GEN_WOVEN_FABRIC,
    PbrMaterialSpec,
    PeriodicPbrSet,
    bake_periodic_pbr_maps,
    bake_periodic_pbr_maps_parallel,
    get_pbr_catalog,
    periodic_fbm2d,
    periodic_ridged2d,
    periodic_worley2d,
    synthesize_catalog_material,
)
from flint.procedural.textures import TexCanvas

comptime _TAU: Float32 = 6.28318530718


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var d = edge1 - edge0
    if abs(d) < Float32(1e-12):
        return Float32(0.0) if x < edge0 else Float32(1.0)
    var t = _clamp01((x - edge0) / d)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    return (
        (UInt32(a & 0xFF) << 24)
        | (UInt32(r & 0xFF) << 16)
        | (UInt32(g & 0xFF) << 8)
        | UInt32(b & 0xFF)
    )


@fieldwise_init
struct ThinFilmParams(Copyable, ImplicitlyCopyable, Movable):
    """View-dependent thin-film interference parameters evaluated per-fragment against `N·V`."""

    var enabled: Bool
    var thickness_min_nm: Float32
    var thickness_max_nm: Float32
    var ior: Float32
    var strength: Float32

    @staticmethod
    def none() -> Self:
        return Self(False, Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0))


def thinfilm_params_for_material(material_id: String) -> ThinFilmParams:
    """Returns view-dependent thin-film parameters for optical/structural-color microstructure materials."""
    if material_id == "thinfilm_soap_iridescent":
        return ThinFilmParams(True, Float32(140.0), Float32(1010.0), Float32(1.333), Float32(0.92))
    if material_id == "precious_opal_matrix":
        return ThinFilmParams(True, Float32(220.0), Float32(920.0), Float32(1.45), Float32(0.75))
    return ThinFilmParams.none()


def thinfilm_interference_rgb(
    thickness_nm: Float32, ior: Float32 = 1.333, cos_theta_t: Float32 = 0.85
) -> Vec3:
    """Computes physically-based RGB reflectance from thin-film optical path difference `2*n*d*cos(theta_t)`.

    Models constructive/destructive interference across R (650nm), G (532nm), B (460nm) with
    a half-wave phase shift at the air->film boundary (adapted from `materials/lib/06_thinfilm.glsl`).
    """
    var opd = Float32(2.0) * ior * max(Float32(0.0), thickness_nm) * _clamp01(cos_theta_t)
    # Half-wave phase shift (pi) -> intensity proportional to sin^2(pi * opd / lambda)
    # Attenuate coherence smoothly at high film thickness (> 2200nm) toward white
    var coherence = Float32(1.0) / (Float32(1.0) + (opd / Float32(2400.0)) * (opd / Float32(2400.0)))
    var pr = sin(Float32(3.14159265) * opd / Float32(650.0))
    var pg = sin(Float32(3.14159265) * opd / Float32(532.0))
    var pb = sin(Float32(3.14159265) * opd / Float32(460.0))
    var r = Float32(0.5) * (Float32(1.0) - coherence) + coherence * (pr * pr)
    var g = Float32(0.5) * (Float32(1.0) - coherence) + coherence * (pg * pg)
    var b = Float32(0.5) * (Float32(1.0) - coherence) + coherence * (pb * pb)
    return Vec3(_clamp01(r), _clamp01(g), _clamp01(b))


def eval_view_dependent_thinfilm(
    thickness_norm: Float32,
    params: ThinFilmParams,
    ndotv: Float32,
) -> Vec3:
    """Evaluates view-dependent Snell-refracted thin-film interference RGB from `thickness_norm ∈ [0,1]` and `N·V`."""
    if not params.enabled:
        return Vec3(1.0, 1.0, 1.0)
    var nv = _clamp01(ndotv)
    var inv_ior = Float32(1.0) / max(Float32(1.0), params.ior)
    var sin2_t = max(Float32(0.0), Float32(1.0) - nv * nv) * (inv_ior * inv_ior)
    var cos_theta_t = sqrt(max(Float32(0.0), Float32(1.0) - sin2_t))
    var thick_nm = params.thickness_min_nm + _clamp01(thickness_norm) * (params.thickness_max_nm - params.thickness_min_nm)
    return thinfilm_interference_rgb(thick_nm, params.ior, cos_theta_t)


def micro_material_ids() -> List[String]:
    """Returns the 8 specialized microstructure PBR material IDs."""
    var ids = List[String]()
    ids.append("thinfilm_soap_iridescent")
    ids.append("damascus_folded_steel")
    ids.append("woven_brocade_silk")
    ids.append("endgrain_oak_rings")
    ids.append("pebbled_leather_grain")
    ids.append("hexagonal_honeycomb")
    ids.append("dendritic_frost_crystal")
    ids.append("precious_opal_matrix")
    return ids^


def is_micro_material_id(material_id: String) -> Bool:
    var ids = micro_material_ids()
    for i in range(len(ids)):
        if ids[i] == material_id:
            return True
    return False


def get_extended_pbr_catalog() -> List[PbrMaterialSpec]:
    """Returns Flint's full 26-material calibrated PBR catalog (18 base + 8 microstructure)."""
    var cat = get_pbr_catalog()
    cat.append(PbrMaterialSpec(
        "thinfilm_soap_iridescent", "optics", Float32(0.35), "uv", Float32(1.333), Float32(0.06), Float32(0.15), Float32(0.004),
        Vec3(0.45, 0.82, 0.95), Vec3(0.92, 0.42, 0.78), Vec3(0.10, 0.14, 0.20), GEN_PLASTER_ORGANIC,
        "soap bubbles, oil slicks, beetle shells, anodized titanium, arcane shields",
        "rough masonry, dirt paths", "gravity drainage, swirling Marangoni bands",
        "precious_opal_matrix, brushed_steel",
    ))
    cat.append(PbrMaterialSpec(
        "damascus_folded_steel", "metal", Float32(0.30), "uv", Float32(2.60), Float32(0.24), Float32(0.95), Float32(0.005),
        Vec3(0.76, 0.78, 0.80), Vec3(0.26, 0.28, 0.31), Vec3(0.16, 0.17, 0.19), GEN_HAMMERED_METAL,
        "swords, daggers, forged blades, ceremonial armor, gun barrels",
        "fabric, terrain", "acid-etched carbon bands, subtle polish sheen",
        "pebbled_leather_grain, endgrain_oak_rings, hammered_iron",
    ))
    cat.append(PbrMaterialSpec(
        "woven_brocade_silk", "fabric", Float32(0.40), "uv", Float32(1.52), Float32(0.48), Float32(0.25), Float32(0.006),
        Vec3(0.58, 0.12, 0.18), Vec3(0.86, 0.68, 0.26), Vec3(0.28, 0.06, 0.09), GEN_WOVEN_FABRIC,
        "royal robes, tapestries, banners, throne upholstery, cloaks",
        "roads, raw rock", "metallic weft sheen, directional weave fuzz",
        "damascus_folded_steel, timber_beam_dark",
    ))
    cat.append(PbrMaterialSpec(
        "endgrain_oak_rings", "wood", Float32(0.50), "uv", Float32(1.52), Float32(0.68), Float32(0.0), Float32(0.012),
        Vec3(0.64, 0.47, 0.29), Vec3(0.36, 0.24, 0.13), Vec3(0.18, 0.12, 0.07), GEN_WOOD_PLANKS,
        "tree stumps, butcher blocks, timber beam ends, log cabins, barrels",
        "metal blades, glass", "radial drying checks, medullary ray bands",
        "oak_planks_weathered, mossy_earth_path",
    ))
    cat.append(PbrMaterialSpec(
        "pebbled_leather_grain", "leather", Float32(0.35), "uv", Float32(1.53), Float32(0.54), Float32(0.0), Float32(0.008),
        Vec3(0.36, 0.22, 0.13), Vec3(0.24, 0.14, 0.08), Vec3(0.13, 0.08, 0.05), GEN_PLASTER_ORGANIC,
        "armor straps, sword hilts, saddles, boots, satchels, book covers",
        "stone walls, water", "worn crest polish, darkened pore creases",
        "damascus_folded_steel, hammered_iron, woven_brocade_silk",
    ))
    cat.append(PbrMaterialSpec(
        "hexagonal_honeycomb", "organic", Float32(0.25), "uv", Float32(1.48), Float32(0.32), Float32(0.0), Float32(0.014),
        Vec3(0.95, 0.72, 0.18), Vec3(0.76, 0.46, 0.08), Vec3(0.98, 0.88, 0.56), GEN_PLASTER_ORGANIC,
        "beehives, wax cells, sci-fi hexagonal composites, bio-meshes",
        "medieval brickwork", "translucent amber glow, crisp wax cell walls",
        "endgrain_oak_rings, mossy_earth_path",
    ))
    cat.append(PbrMaterialSpec(
        "dendritic_frost_crystal", "ice", Float32(0.45), "uv", Float32(1.31), Float32(0.22), Float32(0.0), Float32(0.009),
        Vec3(0.84, 0.93, 0.99), Vec3(0.52, 0.72, 0.88), Vec3(0.24, 0.38, 0.52), GEN_VEINED_STONE,
        "frosted windows, glacier crusts, frozen armor, winter roofs",
        "desert sand, forge metal", "6-fold ice needles, sparkling micro-facets",
        "slate_roof_tiles, granite_quarry",
    ))
    cat.append(PbrMaterialSpec(
        "precious_opal_matrix", "mineral", Float32(0.20), "uv", Float32(1.45), Float32(0.14), Float32(0.08), Float32(0.006),
        Vec3(0.12, 0.14, 0.18), Vec3(0.30, 0.85, 0.75), Vec3(0.06, 0.07, 0.09), GEN_VEINED_STONE,
        "gemstones, enchanted staves, crystal caves, jewelry, arcane relics",
        "dirt paths, wood planks", "structural-color silica flashes inside dark matrix",
        "thinfilm_soap_iridescent, damascus_folded_steel",
    ))
    return cat^


def _hex_periodic_dist(u: Float32, v: Float32, cols: Int, rows: Int) -> Tuple[Float32, Float32]:
    """Exact-periodic hexagonal grid returning `(wall_dist, center_dist)` on `[0,1)^2`."""
    # Use integer-period staggered rectangular cells stretched by sqrt(3) ratio so tile wraps 100% seamlessly
    var gx = u * Float32(cols)
    var gy = v * Float32(rows)
    var best_d1 = Float32(1e9)
    var best_d2 = Float32(1e9)
    var base_ix = Int(floor(gx))
    var base_iy = Int(floor(gy))

    for dy in range(-1, 2):
        var cy_raw = base_iy + dy
        var row_parity = cy_raw & 1
        var x_off = Float32(0.5) if row_parity != 0 else Float32(0.0)
        for dx in range(-1, 2):
            var cx = Float32(base_ix + dx) + x_off
            var cy = Float32(cy_raw) + Float32(0.5)
            var ddx = (gx - cx)
            var ddy = (gy - cy) * Float32(0.8660254)
            var dist = sqrt(ddx * ddx + ddy * ddy)
            if dist < best_d1:
                best_d2 = best_d1
                best_d1 = dist
            elif dist < best_d2:
                best_d2 = dist
    return (max(Float32(0.0), best_d2 - best_d1), best_d1)


comptime _MICRO_THINFILM_SOAP: Int = 0
comptime _MICRO_DAMASCUS_STEEL: Int = 1
comptime _MICRO_BROCADE_SILK: Int = 2
comptime _MICRO_ENDGRAIN_OAK: Int = 3
comptime _MICRO_PEBBLED_LEATHER: Int = 4
comptime _MICRO_HEX_HONEYCOMB: Int = 5
comptime _MICRO_DENDRITIC_FROST: Int = 6
comptime _MICRO_PRECIOUS_OPAL: Int = 7


@fieldwise_init
struct _MicroMatCtx(Copyable, ImplicitlyCopyable, Movable):
    """Row-parallel synthesis context for `synthesize_micro_material` (#080)."""

    var kind: Int
    var res: Int
    var inv_res: Float32
    var seed: UInt32
    var heights_ptr: Int
    var roughs_ptr: Int
    var metals_ptr: Int
    var albedo_px_ptr: Int
    var albedo_h_ptr: Int


def _micro_material_row_worker(ctx_addr: Int, y: Int):
    """Synthesizes scanline `y` of a microstructure material deterministically (bit-identical to serial)."""
    ref ctx = Pointer[_MicroMatCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    var kind = ctx.kind
    var res = ctx.res
    var inv_res = ctx.inv_res
    var seed = ctx.seed
    var heights = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.heights_ptr)
    var roughs = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.roughs_ptr)
    var metals = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.metals_ptr)
    var albedo_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.albedo_px_ptr)
    var albedo_h = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.albedo_h_ptr)

    var v = (Float32(y) + Float32(0.5)) * inv_res
    for x in range(res):
        var u = (Float32(x) + Float32(0.5)) * inv_res
        var idx = y * res + x
        var h_val: Float32
        var rough: Float32
        var met: Float32
        var col: Vec3

        if kind == _MICRO_THINFILM_SOAP:
            var swirl_u = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.55), seed + UInt32(7))
            var swirl_v = periodic_fbm2d(u + Float32(0.37), v + Float32(0.61), 4, 4, 4, Float32(0.55), seed + UInt32(19))
            var thickness_field = periodic_fbm2d(
                u + (swirl_u - Float32(0.5)) * Float32(0.28),
                v + (swirl_v - Float32(0.5)) * Float32(0.28),
                3, 3, 4, Float32(0.5), seed + UInt32(37),
            )
            var ripples = sin((v * Float32(6.0) + swirl_u * Float32(1.4)) * _TAU) * Float32(0.5) + Float32(0.5)
            # View-dependent thin-film workflow: store normalized film thickness in `heights` (mapped by
            # `thinfilm_params_for_material` -> [140nm, 1010nm], IOR 1.333) and keep static albedo
            # view-angle-neutral instead of baking a fixed `cos_theta_t=0.86` rainbow into albedo.
            var thick_norm = _clamp01((thickness_field * Float32(760.0) + ripples * Float32(110.0)) / Float32(870.0))
            var film_density = Float32(0.84) + thick_norm * Float32(0.10)
            col = Vec3(film_density * Float32(0.96), film_density * Float32(0.99), min(Float32(0.98), film_density * Float32(1.03)))
            h_val = thick_norm
            rough = _clamp01(Float32(0.05) + (Float32(1.0) - thickness_field) * Float32(0.08))
            met = Float32(0.04)

        elif kind == _MICRO_DAMASCUS_STEEL:
            var warp_a = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.55), seed + UInt32(11))
            var warp_b = periodic_fbm2d(u + warp_a * Float32(0.22), v + warp_a * Float32(0.16), 6, 6, 4, Float32(0.52), seed + UInt32(29))
            var folds = sin((u * Float32(10.0) + warp_a * Float32(4.2) + warp_b * Float32(2.8)) * _TAU)
            var band = _smoothstep(Float32(-0.35), Float32(0.35), folds)
            var micro = periodic_fbm2d(u, v, 24, 6, 3, Float32(0.5), seed + UInt32(53))
            h_val = _clamp01(Float32(0.38) + band * Float32(0.36) + (micro - Float32(0.5)) * Float32(0.12))
            var bright_steel = Vec3(0.78, 0.80, 0.83)
            var etched_carbon = Vec3(0.22, 0.24, 0.27)
            col = etched_carbon * (Float32(1.0) - band) + bright_steel * band
            col = col * (Float32(0.92) + micro * Float32(0.16))
            rough = _clamp01(Float32(0.18) + (Float32(1.0) - band) * Float32(0.24) + (micro - Float32(0.5)) * Float32(0.08))
            met = _clamp01(Float32(0.90) + band * Float32(0.08))

        elif kind == _MICRO_BROCADE_SILK:
            var threads = 20
            var tx = sin(u * Float32(threads) * _TAU) * Float32(0.5) + Float32(0.5)
            var ty = sin(v * Float32(threads) * _TAU) * Float32(0.5) + Float32(0.5)
            # Periodic jacquard medallion motif (4x4 symmetric harmonic lattice)
            var motif = (
                cos(u * Float32(4.0) * _TAU) * cos(v * Float32(4.0) * _TAU)
                + Float32(0.45) * cos((u + v) * Float32(4.0) * _TAU) * cos((u - v) * Float32(4.0) * _TAU)
            )
            var is_gold = _smoothstep(Float32(0.18), Float32(0.42), motif)
            var twill = sin((u * Float32(threads) + v * Float32(threads)) * _TAU * Float32(0.5))
            var strand = tx if twill >= Float32(0.0) else ty
            var fuzz = periodic_fbm2d(u, v, 16, 16, 3, Float32(0.5), seed + UInt32(41))
            h_val = _clamp01(Float32(0.25) + strand * Float32(0.48) + is_gold * Float32(0.16) + (fuzz - Float32(0.5)) * Float32(0.08))
            var crimson = Vec3(0.56, 0.10, 0.16) * (Float32(0.70) + strand * Float32(0.40))
            var gold = Vec3(0.90, 0.72, 0.28) * (Float32(0.75) + ty * Float32(0.35))
            col = crimson * (Float32(1.0) - is_gold) + gold * is_gold
            rough = _clamp01(Float32(0.56) - is_gold * Float32(0.28) - strand * Float32(0.08))
            met = is_gold * Float32(0.72)

        elif kind == _MICRO_ENDGRAIN_OAK:
            # Periodic concentric heartwood rings centered at (0.5, 0.5) blended cleanly at border via toroidal distance
            var dx = u - Float32(0.5)
            var dy = v - Float32(0.5)
            var r = sqrt(dx * dx + dy * dy)
            var ang = atan2(dy, dx)
            var wobble = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.5), seed + UInt32(17))
            # Periodic radial boundary blending so tile edge wraps seamlessly
            var border_fade = _smoothstep(Float32(0.36), Float32(0.50), max(abs(dx), abs(dy)))
            var ring_arg = (r * Float32(14.0) + wobble * Float32(1.35)) * _TAU
            var rings_core = sin(ring_arg) * Float32(0.5) + Float32(0.5)
            var rings_edge = sin((periodic_fbm2d(u, v, 6, 6, 3, Float32(0.5), seed + UInt32(61)) * Float32(6.0)) * _TAU) * Float32(0.5) + Float32(0.5)
            var rings = rings_core * (Float32(1.0) - border_fade) + rings_edge * border_fade
            # Medullary rays radiating from pith
            var rays = _smoothstep(Float32(0.82), Float32(0.98), abs(sin(ang * Float32(18.0) + wobble * Float32(0.5)))) * (Float32(1.0) - border_fade)
            var pores = periodic_worley2d(u, v, 18, 18, Float32(0.7), seed + UInt32(83))[0]
            h_val = _clamp01(Float32(0.32) + rings * Float32(0.38) + rays * Float32(0.14) - (Float32(1.0) - pores) * Float32(0.10))
            var earlywood = Vec3(0.66, 0.48, 0.30)
            var latewood = Vec3(0.32, 0.21, 0.11)
            col = latewood * (Float32(1.0) - rings) + earlywood * rings + Vec3(0.08, 0.06, 0.03) * rays
            rough = _clamp01(Float32(0.62) + (Float32(1.0) - rings) * Float32(0.18))
            met = Float32(0.0)

        elif kind == _MICRO_PEBBLED_LEATHER:
            var wv = periodic_worley2d(u, v, 14, 14, Float32(0.82), seed + UInt32(23))
            var crease = _smoothstep(Float32(0.02), Float32(0.16), wv[1])
            var dome = _clamp01(Float32(1.0) - wv[0] * Float32(0.95))
            var micro = periodic_fbm2d(u, v, 12, 12, 3, Float32(0.5), seed + UInt32(97))
            h_val = _clamp01(Float32(0.16) + crease * (Float32(0.36) + dome * Float32(0.38)) + (micro - Float32(0.5)) * Float32(0.08))
            var hide_hi = Vec3(0.38, 0.23, 0.13)
            var hide_lo = Vec3(0.24, 0.14, 0.08)
            var crease_col = Vec3(0.11, 0.06, 0.04)
            var cell_col = hide_lo * (Float32(1.0) - wv[2]) + hide_hi * wv[2]
            col = crease_col * (Float32(1.0) - crease) + cell_col * crease
            col = col * (Float32(0.90) + dome * Float32(0.18))
            rough = _clamp01(Float32(0.40) + (Float32(1.0) - crease) * Float32(0.38) - dome * Float32(0.12))
            met = Float32(0.0)

        elif kind == _MICRO_HEX_HONEYCOMB:
            var hx = _hex_periodic_dist(u, v, 8, 8)
            var wall_d = hx[0]
            var wall = Float32(1.0) - _smoothstep(Float32(0.04), Float32(0.12), wall_d)
            var cup = _clamp01(Float32(1.0) - hx[1] * Float32(1.5))
            var wax_var = periodic_fbm2d(u, v, 8, 8, 3, Float32(0.5), seed + UInt32(31))
            h_val = _clamp01(Float32(0.18) + wall * Float32(0.72) + (Float32(1.0) - wall) * cup * Float32(0.15) + (wax_var - Float32(0.5)) * Float32(0.06))
            var wax_col = Vec3(0.98, 0.87, 0.54)
            var honey_col = Vec3(0.88, 0.56, 0.10) * (Float32(0.65) + cup * Float32(0.45))
            col = honey_col * (Float32(1.0) - wall) + wax_col * wall
            rough = _clamp01(Float32(0.22) + wall * Float32(0.36) + (wax_var - Float32(0.5)) * Float32(0.08))
            met = Float32(0.0)

        elif kind == _MICRO_DENDRITIC_FROST:
            # 6-fold crystal interference directions (periodic integer lattice wavevectors)
            var w = periodic_fbm2d(u, v, 6, 6, 4, Float32(0.5), seed + UInt32(47)) * Float32(0.14)
            var r1 = periodic_ridged2d(u + w, v, 6, 6, 4, seed + UInt32(13))
            var r2 = periodic_ridged2d(u * Float32(0.5) + v * Float32(0.5) + w, v - u * Float32(0.5), 8, 8, 4, seed + UInt32(29))
            var r3 = periodic_ridged2d(u - v * Float32(0.5) + w, v * Float32(0.5) + u * Float32(0.5), 8, 8, 4, seed + UInt32(59))
            var crystal = max(r1, max(r2, r3))
            var needle = _smoothstep(Float32(0.52), Float32(0.88), crystal)
            var sparkle = periodic_worley2d(u, v, 24, 24, Float32(0.9), seed + UInt32(73))[2]
            h_val = _clamp01(Float32(0.20) + needle * Float32(0.72) + (sparkle - Float32(0.5)) * Float32(0.08))
            var deep_ice = Vec3(0.32, 0.52, 0.72)
            var frost_hi = Vec3(0.90, 0.96, 1.0)
            col = deep_ice * (Float32(1.0) - needle) + frost_hi * needle
            rough = _clamp01(Float32(0.12) + needle * Float32(0.30) - _smoothstep(Float32(0.85), Float32(0.98), sparkle) * Float32(0.10))
            met = Float32(0.0)

        else:
            # _MICRO_PRECIOUS_OPAL
            var cells = periodic_worley2d(u, v, 10, 10, Float32(0.85), seed + UInt32(67))
            var fine = periodic_worley2d(u, v, 20, 20, Float32(0.85), seed + UInt32(89))
            var vein = periodic_ridged2d(u, v, 4, 4, 4, seed + UInt32(19))
            var flash_mask = _smoothstep(Float32(0.52), Float32(0.84), cells[2]) * _smoothstep(Float32(0.05), Float32(0.22), cells[1])
            var thick_nm = Float32(220.0) + cells[2] * Float32(480.0) + fine[2] * Float32(220.0)
            var flash_rgb = thinfilm_interference_rgb(thick_nm, Float32(1.45), Float32(0.90))
            var matrix = Vec3(0.10, 0.12, 0.16) * (Float32(0.75) + vein * Float32(0.50))
            col = matrix * (Float32(1.0) - flash_mask) + flash_rgb * flash_mask
            h_val = _clamp01(Float32(0.45) + vein * Float32(0.22) + flash_mask * Float32(0.14))
            rough = _clamp01(Float32(0.10) + (Float32(1.0) - flash_mask) * Float32(0.22))
            met = flash_mask * Float32(0.15)

        heights[unsafe_offset=idx] = h_val
        roughs[unsafe_offset=idx] = rough
        metals[unsafe_offset=idx] = met
        albedo_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
        )
        albedo_h[unsafe_offset=idx] = h_val


def synthesize_micro_material(
    material_id: String,
    resolution: Int = 128,
    seed: UInt32 = 101,
    parallel: Bool = True,
) -> PeriodicPbrSet:
    """Synthesizes an exact-periodic (`0.00` seam) microstructure PBR map set.

    Supports all 8 specialized microstructure IDs (row-parallelized via `run_parallel_ctx` when
    `parallel=True`, bit-identical to serial, #080) and delegates any of the 18 base catalog
    IDs seamlessly to `synthesize_catalog_material`.
    """
    if not is_micro_material_id(material_id):
        return synthesize_catalog_material(material_id, resolution, seed)

    var res = max(16, min(1024, resolution))
    var n = res * res
    var albedo = TexCanvas(res, res, 0xFF808080)
    var heights = List[Float32](length=n, fill=Float32(0.5))
    var roughs = List[Float32](length=n, fill=Float32(0.5))
    var metals = List[Float32](length=n, fill=Float32(0.0))
    var inv_res = Float32(1.0) / Float32(res)

    var kind: Int
    var real_size: Float32
    var bump_scale: Float32
    if material_id == "thinfilm_soap_iridescent":
        kind = _MICRO_THINFILM_SOAP; real_size = Float32(0.35); bump_scale = Float32(0.008)
    elif material_id == "damascus_folded_steel":
        kind = _MICRO_DAMASCUS_STEEL; real_size = Float32(0.30); bump_scale = Float32(0.005)
    elif material_id == "woven_brocade_silk":
        kind = _MICRO_BROCADE_SILK; real_size = Float32(0.40); bump_scale = Float32(0.006)
    elif material_id == "endgrain_oak_rings":
        kind = _MICRO_ENDGRAIN_OAK; real_size = Float32(0.50); bump_scale = Float32(0.012)
    elif material_id == "pebbled_leather_grain":
        kind = _MICRO_PEBBLED_LEATHER; real_size = Float32(0.35); bump_scale = Float32(0.008)
    elif material_id == "hexagonal_honeycomb":
        kind = _MICRO_HEX_HONEYCOMB; real_size = Float32(0.25); bump_scale = Float32(0.014)
    elif material_id == "dendritic_frost_crystal":
        kind = _MICRO_DENDRITIC_FROST; real_size = Float32(0.45); bump_scale = Float32(0.009)
    else:
        kind = _MICRO_PRECIOUS_OPAL; real_size = Float32(0.20); bump_scale = Float32(0.006)

    var ctx = _MicroMatCtx(
        kind=kind,
        res=res,
        inv_res=inv_res,
        seed=seed,
        heights_ptr=Int(heights.unsafe_ptr()),
        roughs_ptr=Int(roughs.unsafe_ptr()),
        metals_ptr=Int(metals.unsafe_ptr()),
        albedo_px_ptr=Int(albedo.pixels.unsafe_ptr()),
        albedo_h_ptr=Int(albedo.heights.unsafe_ptr()),
    )
    if parallel:
        var pool = JobPool()
        run_parallel_ctx(pool, res, ctx, _micro_material_row_worker)
    else:
        var ctx_addr = Int(Pointer(to=ctx))
        for y in range(res):
            _micro_material_row_worker(ctx_addr, y)
    _ = ctx

    if parallel:
        return bake_periodic_pbr_maps_parallel(
            albedo,
            heights,
            roughs,
            metals,
            real_size,
            bump_scale,
            max(3, res // 24),
            material_id,
        )
    return bake_periodic_pbr_maps(
        albedo,
        heights,
        roughs,
        metals,
        real_size,
        bump_scale,
        max(3, res // 24),
        material_id,
    )
