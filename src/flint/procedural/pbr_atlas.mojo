"""Expanded 50-Material Agent PBR Atlas, CI PBR Verifier, `llms.txt` & PNG Exporter (`flint.procedural.pbr_atlas`).

Extends Flint's 18-material `pbr_catalog` to 50 physically calibrated seamless
materials across 10 scene categories, adds 6 exact-periodic generator families
(tread/corrugated metal, hardops/brushed/PCB panels, gated-vein marble/stone,
geometric parquet/tiles, organic ground cover, and asphalt/synthetic fabrics)
with a seamless micro-detail pass, CI-ready `verify_pbr_set`, agent search/
object recommendation, `llms.txt` export, and multi-map PNG bundle export.
"""
from std.collections import List
from std.utils import StaticTuple
from std.math import abs, cos, floor, isfinite, max, min, sin, sqrt
from flint.assets.image import encode_png
from flint.assets.json_write import json_quote
from flint.core.ecs import run_parallel_ctx
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.platform.os import make_dirs, write_file_durable
from flint.procedural.pbr_catalog import (
    PbrMaterialSpec,
    PeriodicPbrSet,
    bake_periodic_pbr_maps,
    get_pbr_catalog,
    periodic_fbm2d,
    periodic_ridged2d,
    periodic_worley2d,
    synthesize_catalog_material,
    verify_periodic_seam,
)
from flint.procedural.pbr_weather import WeatheredPbrResult
from flint.procedural.textures import TEX_KIND_ALBEDO, TexCanvas
from flint.render.stage_material import StageMaterial, TextureUploadTarget


comptime _TAU: Float32 = 6.28318530

# Extended periodic generator families (IDs >= 10 so they never collide with pbr_catalog 0..7)
comptime GEN_EXT_TREAD_PLATE: Int = 10
comptime GEN_EXT_HARDOPS_PANEL: Int = 11
comptime GEN_EXT_GATED_MARBLE: Int = 12
comptime GEN_EXT_GEOMETRIC_TILE: Int = 13
comptime GEN_EXT_ORGANIC_GROUND: Int = 14
comptime GEN_EXT_TECH_SYNTH: Int = 15


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _wrap_mod(i: Int, n: Int) -> Int:
    var r = i % n
    return r + n if r < 0 else r


@always_inline
def _hash2_f01(ix: Int, iy: Int, seed: UInt32) -> Float32:
    var h = UInt32(ix) * UInt32(374761393) + UInt32(iy) * UInt32(668265263) + seed * UInt32(1442695041)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


@always_inline
def _pack_argb(a: Int, r: Int, g: Int, b: Int) -> UInt32:
    var ca = UInt32(max(0, min(255, a)))
    var cr = UInt32(max(0, min(255, r)))
    var cg = UInt32(max(0, min(255, g)))
    var cb = UInt32(max(0, min(255, b)))
    return (ca << UInt32(24)) | (cr << UInt32(16)) | (cg << UInt32(8)) | cb


def _to_lower_ascii(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _contains_ci(haystack: String, needle: String) -> Bool:
    var h = _to_lower_ascii(haystack)
    var nd = _to_lower_ascii(needle)
    var hb = h.as_bytes()
    var nb = nd.as_bytes()
    var hl = len(hb)
    var nl = len(nb)
    if nl == 0:
        return True
    if nl > hl:
        return False
    for i in range(hl - nl + 1):
        var ok = True
        for j in range(nl):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _extended_atlas_specs() -> List[PbrMaterialSpec]:
    """32 additional physically calibrated seamless materials across modern/industrial/organic domains."""
    var ext = List[PbrMaterialSpec]()

    # Stone, Marble & Concrete (7)
    ext.append(PbrMaterialSpec(
        "calacatta_gold_marble", "stone", 1.6, "uv", 1.54, 0.16, 0.0, 0.008,
        Vec3(0.88, 0.87, 0.84), Vec3(0.80, 0.78, 0.75), Vec3(0.56, 0.46, 0.30), GEN_EXT_GATED_MARBLE,
        "kitchen counters, luxury lobbies, vanity tops, reception desks, pedestals",
        "dirt paths, ship decks, industrial floors", "subtle polish wear, faint edge chips",
        "brushed_titanium, herringbone_parquet, velvet_upholstery",
    ))
    ext.append(PbrMaterialSpec(
        "nero_marquina_marble", "stone", 1.6, "uv", 1.54, 0.15, 0.0, 0.008,
        Vec3(0.16, 0.16, 0.17), Vec3(0.12, 0.12, 0.13), Vec3(0.82, 0.81, 0.79), GEN_EXT_GATED_MARBLE,
        "fireplace surrounds, modern counters, accent walls, elevator lobbies",
        "rural barns, roads", "fingerprints, micro-scratches",
        "patinated_verdigris_bronze, calacatta_gold_marble, brushed_titanium",
    ))
    ext.append(PbrMaterialSpec(
        "travertine_porous_stone", "stone", 1.8, "box", 1.53, 0.64, 0.0, 0.028,
        Vec3(0.76, 0.70, 0.59), Vec3(0.64, 0.58, 0.48), Vec3(0.45, 0.40, 0.33), GEN_EXT_GATED_MARBLE,
        "roman columns, spa walls, courtyards, museum facades, patio tiles",
        "vehicles, electronics", "mossy pores, water staining, mineral dust",
        "patinated_verdigris_bronze, terracotta_tiles, oak_planks_weathered",
    ))
    ext.append(PbrMaterialSpec(
        "terrazzo_speckled", "stone", 1.2, "uv", 1.52, 0.28, 0.0, 0.007,
        Vec3(0.80, 0.78, 0.74), Vec3(0.42, 0.44, 0.48), Vec3(0.64, 0.38, 0.28), GEN_EXT_GATED_MARBLE,
        "museum floors, cafe counters, modern hallways, transit concourses",
        "cliffs, medieval castles", "foot-traffic polish, light dust",
        "concrete_board_formed, brushed_titanium, subway_ceramic_tile",
    ))
    ext.append(PbrMaterialSpec(
        "concrete_board_formed", "stone", 2.4, "box", 1.52, 0.76, 0.0, 0.022,
        Vec3(0.56, 0.55, 0.53), Vec3(0.46, 0.45, 0.43), Vec3(0.35, 0.34, 0.32), GEN_EXT_GATED_MARBLE,
        "brutalist walls, bunkers, modern galleries, parking garages, retaining walls",
        "fabrics, upholstery", "rain streaks, efflorescence, moss at base",
        "corrugated_steel, diamond_tread_plate, frosted_glass_etched",
    ))
    ext.append(PbrMaterialSpec(
        "polished_granite_grey", "stone", 1.4, "uv", 1.54, 0.20, 0.0, 0.006,
        Vec3(0.44, 0.45, 0.47), Vec3(0.26, 0.27, 0.29), Vec3(0.66, 0.67, 0.68), GEN_EXT_GATED_MARBLE,
        "monuments, civic steps, countertops, bank lobbies, plinths",
        "vegetation, textiles", "rain sheen, light scuffing",
        "brushed_titanium, concrete_board_formed, frosted_glass_etched",
    ))
    ext.append(PbrMaterialSpec(
        "basalt_columnar", "stone", 2.0, "triplanar", 1.55, 0.74, 0.0, 0.048,
        Vec3(0.24, 0.25, 0.27), Vec3(0.17, 0.18, 0.20), Vec3(0.12, 0.12, 0.13), GEN_EXT_GATED_MARBLE,
        "volcanic cliffs, dark caves, coastal sea stacks, fortress foundations",
        "modern kitchens, furniture", "sea spray, lichen, wet sheen",
        "volcanic_scoria, mossy_forest_litter, cobblestone_wet",
    ))

    # Metals & Hard-Surface Panels (9)
    ext.append(PbrMaterialSpec(
        "diamond_tread_plate", "metal", 1.0, "uv", 2.50, 0.34, 0.96, 0.018,
        Vec3(0.62, 0.64, 0.67), Vec3(0.46, 0.48, 0.51), Vec3(0.28, 0.29, 0.31), GEN_EXT_TREAD_PLATE,
        "catwalks, truck beds, factory stairs, cargo ramps, mech decks",
        "bedrooms, organic cliffs", "rust in valleys, oil grime, boot wear",
        "hardops_plate, corrugated_steel, concrete_board_formed",
    ))
    ext.append(PbrMaterialSpec(
        "corrugated_steel", "metal", 2.0, "uv", 2.50, 0.42, 0.92, 0.032,
        Vec3(0.58, 0.60, 0.62), Vec3(0.42, 0.44, 0.46), Vec3(0.26, 0.27, 0.28), GEN_EXT_TREAD_PLATE,
        "warehouses, shipping containers, industrial roofs, shanties, hangars",
        "luxury interiors, furniture", "rust streaks, coastal salt, rain dirt",
        "diamond_tread_plate, concrete_board_formed, asphalt_road_worn",
    ))
    ext.append(PbrMaterialSpec(
        "perforated_metal_mesh", "metal", 0.6, "uv", 2.40, 0.36, 0.94, 0.014,
        Vec3(0.42, 0.44, 0.46), Vec3(0.28, 0.30, 0.32), Vec3(0.14, 0.14, 0.15), GEN_EXT_TREAD_PLATE,
        "speaker grilles, vent covers, server racks, machine guards, balustrades",
        "terrain, masonry", "dust buildup, edge polish",
        "hardops_plate, brushed_titanium, carbon_fiber_twill",
    ))
    ext.append(PbrMaterialSpec(
        "hardops_plate", "metal", 1.2, "uv", 2.45, 0.32, 0.88, 0.020,
        Vec3(0.46, 0.49, 0.53), Vec3(0.34, 0.37, 0.41), Vec3(0.18, 0.20, 0.22), GEN_EXT_HARDOPS_PANEL,
        "sci-fi hulls, robotics armor, industrial enclosures, doors, cockpit panels",
        "organic terrain, medieval cottages", "edge wear, oil streaks, panel seam grime",
        "carbon_fiber_twill, diamond_tread_plate, circuit_board_pcb",
    ))
    ext.append(PbrMaterialSpec(
        "patinated_verdigris_bronze", "metal", 1.2, "uv", 2.30, 0.46, 0.72, 0.020,
        Vec3(0.56, 0.42, 0.26), Vec3(0.36, 0.26, 0.17), Vec3(0.24, 0.56, 0.48), GEN_EXT_HARDOPS_PANEL,
        "statues, cathedral domes, nautical hardware, antique trim, plaques",
        "modern roads, electronics", "verdigris oxidation in crevices, rubbed highlights",
        "travertine_porous_stone, ashlar_limestone, nero_marquina_marble",
    ))
    ext.append(PbrMaterialSpec(
        "brushed_titanium", "metal", 0.8, "uv", 2.60, 0.24, 0.98, 0.005,
        Vec3(0.72, 0.71, 0.69), Vec3(0.60, 0.59, 0.57), Vec3(0.48, 0.47, 0.46), GEN_EXT_HARDOPS_PANEL,
        "appliances, precision instruments, aircraft trim, watches, laptops",
        "soil, foliage", "micro-scratches, subtle oil smudges",
        "calacatta_gold_marble, carbon_fiber_twill, frosted_glass_etched",
    ))
    ext.append(PbrMaterialSpec(
        "anodized_aluminum", "metal", 0.8, "uv", 2.40, 0.30, 0.90, 0.004,
        Vec3(0.26, 0.32, 0.40), Vec3(0.20, 0.25, 0.32), Vec3(0.15, 0.19, 0.24), GEN_EXT_HARDOPS_PANEL,
        "audio gear, drones, bike frames, camera bodies, CNC enclosures",
        "medieval stonework, soil", "silver edge wear, light dust",
        "brushed_titanium, rubber_gym_mat, carbon_fiber_twill",
    ))
    ext.append(PbrMaterialSpec(
        "carbon_fiber_twill", "tech", 0.35, "uv", 1.65, 0.22, 0.18, 0.006,
        Vec3(0.18, 0.19, 0.21), Vec3(0.12, 0.13, 0.14), Vec3(0.24, 0.25, 0.27), GEN_EXT_HARDOPS_PANEL,
        "sports cars, drones, aerospace panels, racing helmets, robotics limbs",
        "rustic cabins, castles", "clearcoat swirls, light road dust",
        "brushed_titanium, anodized_aluminum, hardops_plate",
    ))
    ext.append(PbrMaterialSpec(
        "circuit_board_pcb", "tech", 0.30, "uv", 1.56, 0.34, 0.22, 0.009,
        Vec3(0.11, 0.34, 0.20), Vec3(0.15, 0.42, 0.25), Vec3(0.74, 0.62, 0.28), GEN_EXT_HARDOPS_PANEL,
        "electronics interiors, control consoles, server blades, cyberpunk props",
        "architecture facades, terrain", "light dust, flux residue",
        "hardops_plate, brushed_titanium, perforated_metal_mesh",
    ))

    # Geometric Tiles & Parquet Flooring (5)
    ext.append(PbrMaterialSpec(
        "herringbone_parquet", "wood", 1.5, "uv", 1.50, 0.34, 0.0, 0.010,
        Vec3(0.54, 0.38, 0.23), Vec3(0.40, 0.28, 0.16), Vec3(0.18, 0.13, 0.08), GEN_EXT_GEOMETRIC_TILE,
        "living rooms, galleries, apartments, boutique floors, studies",
        "exterior roofs, roads", "foot-traffic sheen, dust in seams",
        "calacatta_gold_marble, velvet_upholstery, leather_stitched",
    ))
    ext.append(PbrMaterialSpec(
        "chevron_oak_floor", "wood", 1.6, "uv", 1.50, 0.38, 0.0, 0.011,
        Vec3(0.62, 0.48, 0.32), Vec3(0.48, 0.36, 0.23), Vec3(0.22, 0.16, 0.10), GEN_EXT_GEOMETRIC_TILE,
        "modern bedrooms, studios, showrooms, dining rooms",
        "bunkers, damp caves", "soft scuffs, sunlit fade",
        "terrazzo_speckled, subway_ceramic_tile, velvet_upholstery",
    ))
    ext.append(PbrMaterialSpec(
        "subway_ceramic_tile", "tiles", 1.0, "uv", 1.52, 0.16, 0.0, 0.014,
        Vec3(0.86, 0.87, 0.86), Vec3(0.79, 0.80, 0.79), Vec3(0.55, 0.56, 0.54), GEN_EXT_GEOMETRIC_TILE,
        "kitchen backsplashes, bathrooms, metro stations, cafe walls, labs",
        "terrain, tree trunks", "grout grime, water droplets, soap film",
        "terrazzo_speckled, brushed_titanium, concrete_board_formed",
    ))
    ext.append(PbrMaterialSpec(
        "hex_mosaic_tile", "tiles", 0.8, "uv", 1.52, 0.24, 0.0, 0.012,
        Vec3(0.26, 0.44, 0.48), Vec3(0.78, 0.80, 0.78), Vec3(0.52, 0.53, 0.51), GEN_EXT_GEOMETRIC_TILE,
        "bathroom floors, pool decks, restaurant entries, decorative alcoves",
        "vehicles, weapons", "wet sheen, grout darkening",
        "subway_ceramic_tile, travertine_porous_stone, brushed_titanium",
    ))
    ext.append(PbrMaterialSpec(
        "checker_vinyl_tile", "tiles", 1.2, "uv", 1.49, 0.28, 0.0, 0.005,
        Vec3(0.82, 0.80, 0.76), Vec3(0.18, 0.19, 0.21), Vec3(0.42, 0.42, 0.42), GEN_EXT_GEOMETRIC_TILE,
        "retro diners, workshops, utility rooms, bowling alleys, kitchens",
        "castles, forests", "shoe scuffs, wax polish variation",
        "subway_ceramic_tile, brushed_titanium, leather_stitched",
    ))

    # Organic Ground Cover & Terrain (6)
    ext.append(PbrMaterialSpec(
        "mossy_forest_litter", "terrain", 2.0, "triplanar", 1.46, 0.86, 0.0, 0.044,
        Vec3(0.26, 0.22, 0.14), Vec3(0.20, 0.32, 0.14), Vec3(0.36, 0.25, 0.14), GEN_EXT_ORGANIC_GROUND,
        "forest floors, woodland trails, ruined courtyards, shaded embankments",
        "interiors, clean machinery", "damp soil, dew sheen, fallen twigs",
        "basalt_columnar, fieldstone_wall, oak_planks_weathered",
    ))
    ext.append(PbrMaterialSpec(
        "pine_needle_floor", "terrain", 1.8, "triplanar", 1.46, 0.88, 0.0, 0.036,
        Vec3(0.42, 0.26, 0.15), Vec3(0.28, 0.18, 0.11), Vec3(0.22, 0.28, 0.14), GEN_EXT_ORGANIC_GROUND,
        "conifer forests, mountain trails, campsites, cabin yards",
        "urban plazas, interiors", "rain darkening, mud patches",
        "cedar_shingles, fieldstone_wall, mossy_forest_litter",
    ))
    ext.append(PbrMaterialSpec(
        "snow_windpacked", "terrain", 2.5, "triplanar", 1.31, 0.56, 0.0, 0.032,
        Vec3(0.86, 0.89, 0.92), Vec3(0.76, 0.81, 0.87), Vec3(0.68, 0.74, 0.82), GEN_EXT_ORGANIC_GROUND,
        "alpine slopes, winter roads, tundra, snowdrifts, roof caps",
        "deserts, molten zones", "icy crust glare, wind ripples",
        "basalt_columnar, slate_roof_tiles, pine_needle_floor",
    ))
    ext.append(PbrMaterialSpec(
        "dry_cracked_mud", "terrain", 2.0, "triplanar", 1.48, 0.90, 0.0, 0.042,
        Vec3(0.52, 0.41, 0.30), Vec3(0.40, 0.31, 0.22), Vec3(0.18, 0.14, 0.10), GEN_EXT_ORGANIC_GROUND,
        "dry lakebeds, canyon floors, desert flats, parched riverbanks",
        "wet docks, modern lobbies", "windblown dust, cracked crevices",
        "travertine_porous_stone, beach_sand_rippled, terracotta_tiles",
    ))
    ext.append(PbrMaterialSpec(
        "beach_sand_rippled", "terrain", 2.2, "triplanar", 1.50, 0.82, 0.0, 0.034,
        Vec3(0.76, 0.68, 0.53), Vec3(0.65, 0.57, 0.44), Vec3(0.54, 0.47, 0.36), GEN_EXT_ORGANIC_GROUND,
        "beaches, sand dunes, coastal coves, desert washes",
        "factories, offices", "wet tide darkening, shell grit",
        "oak_planks_weathered, dry_cracked_mud, basalt_columnar",
    ))
    ext.append(PbrMaterialSpec(
        "volcanic_scoria", "terrain", 2.0, "triplanar", 1.54, 0.88, 0.0, 0.052,
        Vec3(0.22, 0.19, 0.18), Vec3(0.32, 0.21, 0.17), Vec3(0.13, 0.12, 0.12), GEN_EXT_ORGANIC_GROUND,
        "lava fields, calderas, dark slag heaps, alien wastelands",
        "living rooms, clean props", "ash dust, sharp vesicular cavities",
        "basalt_columnar, hammered_iron, dry_cracked_mud",
    ))

    # Roads, Rubber, Fabrics & Glass (5)
    ext.append(PbrMaterialSpec(
        "asphalt_road_worn", "roads", 3.0, "uv", 1.50, 0.78, 0.0, 0.022,
        Vec3(0.24, 0.25, 0.26), Vec3(0.18, 0.19, 0.20), Vec3(0.36, 0.36, 0.35), GEN_EXT_TECH_SYNTH,
        "city streets, highways, parking lots, airport tarmacs, driveways",
        "interior walls, furniture", "rain puddles, tire polish, hairline cracks",
        "concrete_board_formed, corrugated_steel, diamond_tread_plate",
    ))
    ext.append(PbrMaterialSpec(
        "rubber_gym_mat", "rubber", 1.0, "uv", 1.52, 0.66, 0.0, 0.010,
        Vec3(0.18, 0.18, 0.19), Vec3(0.14, 0.14, 0.15), Vec3(0.34, 0.42, 0.52), GEN_EXT_TECH_SYNTH,
        "gym floors, grips, cable sheathing, anti-slip pads, tires",
        "medieval castles, roofs", "chalk dust, scuff polish",
        "anodized_aluminum, brushed_titanium, concrete_board_formed",
    ))
    ext.append(PbrMaterialSpec(
        "leather_stitched", "fabric", 0.6, "uv", 1.48, 0.44, 0.0, 0.012,
        Vec3(0.38, 0.23, 0.15), Vec3(0.28, 0.17, 0.11), Vec3(0.68, 0.58, 0.44), GEN_EXT_TECH_SYNTH,
        "sofas, car seats, jackets, saddles, tool pouches, book covers",
        "roads, exteriors", "crease patina, rubbed sheen",
        "herringbone_parquet, brushed_titanium, oak_planks_weathered",
    ))
    ext.append(PbrMaterialSpec(
        "velvet_upholstery", "fabric", 0.5, "uv", 1.45, 0.88, 0.0, 0.008,
        Vec3(0.20, 0.30, 0.36), Vec3(0.14, 0.22, 0.28), Vec3(0.30, 0.42, 0.48), GEN_EXT_TECH_SYNTH,
        "sofas, armchairs, theatre curtains, cushions, headboards",
        "wet docks, terrain", "nap direction sheen, light lint",
        "calacatta_gold_marble, herringbone_parquet, patinated_verdigris_bronze",
    ))
    ext.append(PbrMaterialSpec(
        "frosted_glass_etched", "glass", 1.0, "uv", 1.52, 0.26, 0.0, 0.004,
        Vec3(0.76, 0.82, 0.83), Vec3(0.68, 0.75, 0.77), Vec3(0.84, 0.88, 0.89), GEN_EXT_TECH_SYNTH,
        "office partitions, shower doors, lamp diffusers, skylights, modern windows",
        "roads, organic ground", "condensation droplets, edge dust",
        "brushed_titanium, concrete_board_formed, anodized_aluminum",
    ))

    return ext^


def get_pbr_atlas() -> List[PbrMaterialSpec]:
    """Returns the complete 50-material Agent PBR Atlas (18 base + 32 extended)."""
    var all_specs = get_pbr_catalog()
    var ext = _extended_atlas_specs()
    for i in range(len(ext)):
        all_specs.append(ext[i].copy())
    return all_specs^


struct _PbrAtlasCtx(Movable):
    var spec_addr: Int
    var out_albedo: Int
    var out_albedo_heights: Int
    var out_heights: Int
    var out_roughs: Int
    var out_metals: Int
    var res: Int
    var seed: UInt32

    def __init__(out self):
        self.spec_addr = 0
        self.out_albedo = 0
        self.out_albedo_heights = 0
        self.out_heights = 0
        self.out_roughs = 0
        self.out_metals = 0
        self.res = 0
        self.seed = UInt32(101)


def _pbr_atlas_row_worker(ctx_addr: Int, y: Int):
    var ctx = Pointer[_PbrAtlasCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    ref sp = Pointer[PbrMaterialSpec, ImmutAnyOrigin](unsafe_from_address=ctx[].spec_addr)[]
    var res = ctx[].res
    var seed = ctx[].seed
    var out_alb = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx[].out_albedo)
    var out_ah = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_albedo_heights)
    var out_h = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_heights)
    var out_r = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_roughs)
    var out_m = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx[].out_metals)
    var inv_res = Float32(1.0) / Float32(res)
    var v = (Float32(y) + Float32(0.5)) * inv_res

    for x in range(res):
        var u = (Float32(x) + Float32(0.5)) * inv_res
        var idx = y * res + x
        var h_val: Float32
        var col: Vec3
        var rough: Float32
        var met = sp.base_metallic

        # Seamless high-frequency micro-detail pass
        var micro = periodic_fbm2d(u, v, 16, 16, 3, Float32(0.5), seed + UInt32(191))

        if sp.generator_family == GEN_EXT_TREAD_PLATE:
            if sp.id == "corrugated_steel":
                var wave = sin(u * Float32(10.0) * _TAU) * Float32(0.5) + Float32(0.5)
                var brush = periodic_fbm2d(u, v, 4, 24, 3, Float32(0.5), seed + UInt32(17))
                h_val = _clamp01(Float32(0.18) + wave * Float32(0.68) + (brush - Float32(0.5)) * Float32(0.08))
                col = (sp.color_a * wave + sp.color_b * (Float32(1.0) - wave)) * (Float32(0.92) + brush * Float32(0.16))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - wave) * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.10))
            elif sp.id == "perforated_metal_mesh":
                var gx = u * Float32(12.0)
                var gy = v * Float32(12.0)
                var fx = gx - floor(gx) - Float32(0.5)
                var fy = gy - floor(gy) - Float32(0.5)
                var d = sqrt(fx * fx + fy * fy)
                var rim = _clamp01((d - Float32(0.24)) / Float32(0.08))
                h_val = _clamp01(Float32(0.08) + rim * Float32(0.76) + (micro - Float32(0.5)) * Float32(0.06))
                col = sp.mortar_color * (Float32(1.0) - rim) + (sp.color_a * (Float32(0.8) + micro * Float32(0.2))) * rim
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - rim) * Float32(0.45))
                met = sp.base_metallic * rim
            else:
                # Diamond tread plate (alternating orthogonal lozenges)
                var cells = 8
                var gx = u * Float32(cells)
                var gy = v * Float32(cells)
                var cx = _wrap_mod(Int(floor(gx)), cells)
                var cy = _wrap_mod(Int(floor(gy)), cells)
                var fx = gx - floor(gx) - Float32(0.5)
                var fy = gy - floor(gy) - Float32(0.5)
                var orient = (cx + cy) % 2
                var lx = fx if orient == 0 else fy
                var ly = fy if orient == 0 else fx
                var lozenge = _clamp01(Float32(1.0) - (abs(lx) * Float32(2.8) + abs(ly) * Float32(7.5)))
                var tread = _clamp01(lozenge * Float32(2.4))
                h_val = _clamp01(Float32(0.28) + tread * Float32(0.58) + (micro - Float32(0.5)) * Float32(0.08))
                col = sp.color_b * (Float32(1.0) - tread) + sp.color_a * tread
                col = col * (Float32(0.92) + micro * Float32(0.16))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - tread) * Float32(0.18) + (micro - Float32(0.5)) * Float32(0.08))

        elif sp.generator_family == GEN_EXT_HARDOPS_PANEL:
            if sp.id == "carbon_fiber_twill":
                var wv = 20
                var tu = u * Float32(wv)
                var tv = v * Float32(wv)
                var diag = Int(floor(tu)) + Int(floor(tv))
                var band = ((diag % 4) + 4) % 4
                var is_warp = band < 2
                var sheen = (sin(tu * _TAU) * Float32(0.5) + Float32(0.5)) if is_warp else (sin(tv * _TAU) * Float32(0.5) + Float32(0.5))
                h_val = _clamp01(Float32(0.35) + sheen * Float32(0.45) + (micro - Float32(0.5)) * Float32(0.06))
                var base_cf = sp.color_a if is_warp else sp.color_b
                col = base_cf * (Float32(0.75) + sheen * Float32(0.38))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - sheen) * Float32(0.14))
            elif sp.id == "brushed_titanium" or sp.id == "anodized_aluminum":
                var streak = periodic_fbm2d(u, v, 2, 32, 3, Float32(0.55), seed + UInt32(23))
                h_val = _clamp01(Float32(0.46) + (streak - Float32(0.5)) * Float32(0.24) + (micro - Float32(0.5)) * Float32(0.08))
                col = sp.color_a * streak + sp.color_b * (Float32(1.0) - streak)
                rough = _clamp01(sp.base_roughness + (streak - Float32(0.5)) * Float32(0.12))
            elif sp.id == "circuit_board_pcb":
                var gx = u * Float32(8.0)
                var gy = v * Float32(8.0)
                var fx = gx - floor(gx)
                var fy = gy - floor(gy)
                var trace_x = _clamp01(Float32(1.0) - abs(fx - Float32(0.5)) * Float32(18.0))
                var trace_y = _clamp01(Float32(1.0) - abs(fy - Float32(0.5)) * Float32(18.0))
                var pad_d = sqrt((fx - Float32(0.2)) * (fx - Float32(0.2)) + (fy - Float32(0.2)) * (fy - Float32(0.2)))
                var pad = _clamp01((Float32(0.11) - pad_d) * Float32(20.0))
                var trace = max(trace_x, trace_y)
                h_val = _clamp01(Float32(0.28) + trace * Float32(0.25) + pad * Float32(0.36) + (micro - Float32(0.5)) * Float32(0.05))
                var board = sp.color_a * (Float32(1.0) - trace * Float32(0.6)) + sp.color_b * (trace * Float32(0.6))
                col = board * (Float32(1.0) - pad) + sp.mortar_color * pad
                rough = _clamp01(sp.base_roughness - pad * Float32(0.16) + (micro - Float32(0.5)) * Float32(0.08))
                met = _clamp01(sp.base_metallic + pad * Float32(0.75))
            else:
                # Machined hardops panel or patinated bronze with recessed seams & rivets
                var px = u * Float32(2.0)
                var py = v * Float32(2.0)
                var fx = px - floor(px)
                var fy = py - floor(py)
                var edge_d = min(min(fx, Float32(1.0) - fx), min(fy, Float32(1.0) - fy))
                var seam = _clamp01((edge_d - Float32(0.015)) / Float32(0.025))
                var pat = periodic_fbm2d(u, v, 6, 6, 4, Float32(0.55), seed + UInt32(51))
                var pat_mask = _clamp01((Float32(1.0) - seam) * Float32(0.75) + max(Float32(0.0), pat - Float32(0.55)) * Float32(1.4))
                h_val = _clamp01(Float32(0.16) + seam * Float32(0.62) + (pat - Float32(0.5)) * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.06))
                var base_p = sp.color_a * (Float32(0.6) + pat * Float32(0.4)) + sp.color_b * (Float32(0.4) - pat * Float32(0.4))
                var pm_k = Float32(0.75) if sp.id == "patinated_verdigris_bronze" else Float32(0.45)
                col = base_p * (Float32(1.0) - pat_mask * pm_k) + sp.mortar_color * (pat_mask * pm_k)
                rough = _clamp01(sp.base_roughness + pat_mask * Float32(0.32) + (micro - Float32(0.5)) * Float32(0.08))
                met = _clamp01(sp.base_metallic * (Float32(1.0) - pat_mask * Float32(0.65)))

        elif sp.generator_family == GEN_EXT_GATED_MARBLE:
            if sp.id == "terrazzo_speckled":
                var chips = periodic_worley2d(u, v, 14, 14, Float32(0.88), seed + UInt32(19))
                var chip_mask = _clamp01((Float32(0.30) - chips[0]) * Float32(9.0))
                var chip_col = sp.color_b if chips[2] < Float32(0.55) else sp.mortar_color
                h_val = _clamp01(Float32(0.52) + chip_mask * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.08))
                col = (sp.color_a * (Float32(1.0) - chip_mask) + chip_col * chip_mask) * (Float32(0.94) + micro * Float32(0.12))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - chip_mask) * Float32(0.08) + (micro - Float32(0.5)) * Float32(0.06))
            elif sp.id == "concrete_board_formed":
                var boards = 6
                var bf = v * Float32(boards)
                var bfrac = bf - floor(bf)
                var bseam = _clamp01(min(bfrac, Float32(1.0) - bfrac) / Float32(0.04))
                var grain = periodic_fbm2d(u, v, 3, 18, 4, Float32(0.55), seed + UInt32(67))
                var pores = periodic_worley2d(u, v, 16, 16, Float32(0.8), seed + UInt32(91))
                var pit = _clamp01((Float32(0.16) - pores[0]) * Float32(8.0))
                h_val = _clamp01(Float32(0.24) + bseam * (Float32(0.48) + grain * Float32(0.18)) - pit * Float32(0.22))
                col = (sp.color_a * grain + sp.color_b * (Float32(1.0) - grain)) * (Float32(0.88) + bseam * Float32(0.14))
                col = col * (Float32(1.0) - pit * Float32(0.32))
                rough = _clamp01(sp.base_roughness + pit * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.10))
            else:
                # Gated multi-scale marble / travertine / granite / basalt vein network
                var warp = periodic_fbm2d(u, v, 3, 3, 4, Float32(0.52), seed + UInt32(11))
                var gate = periodic_fbm2d(u, v, 2, 2, 3, Float32(0.55), seed + UInt32(41))
                var vein_primary = periodic_ridged2d(u + warp * Float32(0.22), v + warp * Float32(0.18), 3, 3, 4, seed + UInt32(29))
                var vein_fine = periodic_ridged2d(u + warp * Float32(0.14), v - warp * Float32(0.14), 8, 8, 3, seed + UInt32(83))
                var vein = _clamp01(((vein_primary - Float32(0.66)) * Float32(4.2) + (vein_fine - Float32(0.74)) * Float32(2.6)) * _clamp01((gate - Float32(0.25)) * Float32(2.0)))
                h_val = _clamp01(Float32(0.56) - vein * Float32(0.22) + (warp - Float32(0.5)) * Float32(0.16) + (micro - Float32(0.5)) * Float32(0.08))
                var rock = sp.color_a * (Float32(0.55) + warp * Float32(0.45)) + sp.color_b * (Float32(0.45) - warp * Float32(0.45))
                col = (rock * (Float32(1.0) - vein) + sp.mortar_color * vein) * (Float32(0.93) + micro * Float32(0.14))
                rough = _clamp01(sp.base_roughness + vein * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.08))

        elif sp.generator_family == GEN_EXT_GEOMETRIC_TILE:
            if sp.id == "herringbone_parquet" or sp.id == "chevron_oak_floor":
                var cells = 8
                var gx = u * Float32(cells) + Float32(0.5)
                var gy = v * Float32(cells) + Float32(0.5)
                var ix = _wrap_mod(Int(floor(gx)), cells)
                var iy = _wrap_mod(Int(floor(gy)), cells)
                var fx = gx - floor(gx)
                var fy = gy - floor(gy)
                var is_h = ((ix + iy) % 2) == 0
                var edge_d = min(min(fx, Float32(1.0) - fx), min(fy, Float32(1.0) - fy))
                var gap = _clamp01(edge_d / Float32(0.055))
                var p_hash = _hash2_f01(ix, iy, seed)
                var wood_g = periodic_fbm2d(u, v, 16 if is_h else 4, 4 if is_h else 16, 3, Float32(0.5), seed + UInt32(31))
                h_val = _clamp01(Float32(0.18) + gap * (Float32(0.58) + wood_g * Float32(0.18)))
                var plank_c = (sp.color_a * p_hash + sp.color_b * (Float32(1.0) - p_hash)) * (Float32(0.84) + wood_g * Float32(0.30))
                col = sp.mortar_color * (Float32(1.0) - gap) + plank_c * gap
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - gap) * Float32(0.25) + (wood_g - Float32(0.5)) * Float32(0.10))
            else:
                # Subway ceramic, hex mosaic, or checker vinyl tile (half-cell phase keeps borders inside tiles)
                var cols = 4 if sp.id != "hex_mosaic_tile" else 8
                var rows = 8 if sp.id == "subway_ceramic_tile" else cols
                var rf = v * Float32(rows) + Float32(0.5)
                var row_i = _wrap_mod(Int(floor(rf)), rows)
                var row_f = rf - floor(rf)
                var stag = Float32(0.5) if (sp.id != "checker_vinyl_tile" and row_i % 2 == 1) else Float32(0.0)
                var cf = u * Float32(cols) + stag + Float32(0.5)
                var col_i = _wrap_mod(Int(floor(cf)), cols)
                var col_f = cf - floor(cf)
                var grout_w = Float32(0.055) if sp.id != "checker_vinyl_tile" else Float32(0.025)
                var ed = min(min(col_f, Float32(1.0) - col_f), min(row_f, Float32(1.0) - row_f))
                var tile = _clamp01(ed / grout_w)
                var alt = ((col_i + row_i) % 2) == 0
                var tc = sp.color_a if (alt or sp.id == "subway_ceramic_tile") else sp.color_b
                h_val = _clamp01(Float32(0.16) + tile * Float32(0.68) + (micro - Float32(0.5)) * Float32(0.05))
                col = sp.mortar_color * (Float32(1.0) - tile) + (tc * (Float32(0.95) + micro * Float32(0.10))) * tile
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - tile) * Float32(0.55) + (micro - Float32(0.5)) * Float32(0.05))

        elif sp.generator_family == GEN_EXT_ORGANIC_GROUND:
            if sp.id == "dry_cracked_mud":
                var wv = periodic_worley2d(u, v, 7, 7, Float32(0.88), seed + UInt32(13))
                var crack = _clamp01((wv[1] - Float32(0.03)) / Float32(0.09))
                var dust = periodic_fbm2d(u, v, 8, 8, 4, Float32(0.52), seed + UInt32(59))
                h_val = _clamp01(Float32(0.08) + crack * (Float32(0.66) + dust * Float32(0.18)))
                var plate = sp.color_a * dust + sp.color_b * (Float32(1.0) - dust)
                col = sp.mortar_color * (Float32(1.0) - crack) + plate * crack
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - crack) * Float32(0.08))
            elif sp.id == "beach_sand_rippled" or sp.id == "snow_windpacked":
                var warp = periodic_fbm2d(u, v, 3, 3, 3, Float32(0.5), seed + UInt32(27))
                var rip = sin((v * Float32(9.0) + warp * Float32(1.4)) * _TAU) * Float32(0.5) + Float32(0.5)
                h_val = _clamp01(Float32(0.24) + rip * Float32(0.52) + (micro - Float32(0.5)) * Float32(0.14))
                col = (sp.color_a * rip + sp.color_b * (Float32(1.0) - rip)) * (Float32(0.94) + micro * Float32(0.12))
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - rip) * Float32(0.12) + (micro - Float32(0.5)) * Float32(0.10))
            else:
                # Mossy forest litter / pine needle floor / volcanic scoria
                var macro = periodic_fbm2d(u, v, 4, 4, 4, Float32(0.55), seed + UInt32(5))
                var scatter = periodic_worley2d(u, v, 14, 14, Float32(0.92), seed + UInt32(47))
                var tuft = _clamp01((Float32(0.36) - scatter[0]) * Float32(4.0))
                h_val = _clamp01(macro * Float32(0.52) + tuft * Float32(0.34) + micro * Float32(0.14))
                var base_g = sp.color_a * macro + sp.color_b * (Float32(1.0) - macro)
                col = (base_g * (Float32(1.0) - tuft * Float32(0.55)) + sp.mortar_color * (tuft * Float32(0.55))) * (Float32(0.88) + micro * Float32(0.24))
                rough = _clamp01(sp.base_roughness + (micro - Float32(0.5)) * Float32(0.12))

        else:
            # GEN_EXT_TECH_SYNTH: asphalt, rubber gym mat, stitched leather, velvet, frosted glass
            if sp.id == "leather_stitched":
                var grain = periodic_worley2d(u, v, 18, 18, Float32(0.85), seed + UInt32(31))
                var cell = _clamp01(grain[1] * Float32(3.5))
                var stitch_band = _clamp01(Float32(1.0) - abs(v - Float32(0.5)) * Float32(40.0))
                var dash = Float32(1.0) if (sin(u * Float32(28.0) * _TAU) > Float32(0.15)) else Float32(0.0)
                var stitch = stitch_band * dash
                h_val = _clamp01(Float32(0.32) + cell * Float32(0.40) + stitch * Float32(0.24))
                var lcol = (sp.color_a * cell + sp.color_b * (Float32(1.0) - cell)) * (Float32(0.92) + micro * Float32(0.16))
                col = lcol * (Float32(1.0) - stitch) + sp.mortar_color * stitch
                rough = _clamp01(sp.base_roughness + (Float32(1.0) - cell) * Float32(0.18) + stitch * Float32(0.30))
            elif sp.id == "asphalt_road_worn":
                var agg = periodic_worley2d(u, v, 20, 20, Float32(0.9), seed + UInt32(61))
                var wear = periodic_fbm2d(u, v, 3, 3, 4, Float32(0.55), seed + UInt32(79))
                var spec = _clamp01((Float32(0.22) - agg[0]) * Float32(7.0))
                h_val = _clamp01(Float32(0.32) + wear * Float32(0.34) + spec * Float32(0.24) + (micro - Float32(0.5)) * Float32(0.10))
                var tar = sp.color_a * wear + sp.color_b * (Float32(1.0) - wear)
                col = tar * (Float32(1.0) - spec * Float32(0.45)) + sp.mortar_color * (spec * Float32(0.45))
                rough = _clamp01(sp.base_roughness - wear * Float32(0.14) + (micro - Float32(0.5)) * Float32(0.12))
            else:
                # Rubber gym mat, velvet upholstery, frosted etched glass
                var macro = periodic_fbm2d(u, v, 6, 6, 4, Float32(0.52), seed + UInt32(13))
                var fleck = periodic_worley2d(u, v, 18, 18, Float32(0.9), seed + UInt32(89))
                var dot_m = _clamp01((Float32(0.18) - fleck[0]) * Float32(8.0)) if sp.id == "rubber_gym_mat" else Float32(0.0)
                h_val = _clamp01(Float32(0.42) + (macro - Float32(0.5)) * Float32(0.24) + (micro - Float32(0.5)) * Float32(0.16))
                var base_s = sp.color_a * macro + sp.color_b * (Float32(1.0) - macro)
                col = (base_s * (Float32(1.0) - dot_m * Float32(0.6)) + sp.mortar_color * (dot_m * Float32(0.6))) * (Float32(0.94) + micro * Float32(0.12))
                rough = _clamp01(sp.base_roughness + (micro - Float32(0.5)) * Float32(0.10))

        out_h[unsafe_offset=idx] = h_val
        out_r[unsafe_offset=idx] = rough
        out_m[unsafe_offset=idx] = met
        out_alb[unsafe_offset=idx] = _pack_argb(
            255,
            Int(_clamp01(col.x) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.y) * Float32(255.0) + Float32(0.5)),
            Int(_clamp01(col.z) * Float32(255.0) + Float32(0.5)),
        )
        out_ah[unsafe_offset=idx] = h_val


struct _PbrNormalBakeCtx(Copyable, ImplicitlyCopyable, Movable):
    var heights_ptr: Int
    var nx_ptr: Int
    var ny_ptr: Int
    var nz_ptr: Int
    var normal_px_ptr: Int
    var w: Int
    var h: Int
    var slope_scale: Float32

    def __init__(out self):
        self.heights_ptr = 0
        self.nx_ptr = 0
        self.ny_ptr = 0
        self.nz_ptr = 0
        self.normal_px_ptr = 0
        self.w = 0
        self.h = 0
        self.slope_scale = Float32(1.0)


def _pbr_sobel_normal_row_worker(ctx_addr: Int, y: Int):
    ref ctx = Pointer[_PbrNormalBakeCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[]
    var w = ctx.w
    var h = ctx.h
    var slope_scale = ctx.slope_scale
    var heights = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.heights_ptr)
    var nx_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nx_ptr)
    var ny_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.ny_ptr)
    var nz_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nz_ptr)
    var nrm_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.normal_px_ptr)
    var ym = _wrap_mod(y - 1, h)
    var yp = _wrap_mod(y + 1, h)
    for x in range(w):
        var xm = _wrap_mod(x - 1, w)
        var xp = _wrap_mod(x + 1, w)
        var h00 = heights[unsafe_offset=ym * w + xm]
        var h10 = heights[unsafe_offset=ym * w + x]
        var h20 = heights[unsafe_offset=ym * w + xp]
        var h01 = heights[unsafe_offset=y * w + xm]
        var h21 = heights[unsafe_offset=y * w + xp]
        var h02 = heights[unsafe_offset=yp * w + xm]
        var h12 = heights[unsafe_offset=yp * w + x]
        var h22 = heights[unsafe_offset=yp * w + xp]
        var gx = (h20 + Float32(2.0) * h21 + h22) - (h00 + Float32(2.0) * h01 + h02)
        var gy = (h02 + Float32(2.0) * h12 + h22) - (h00 + Float32(2.0) * h10 + h20)
        var nv = Vec3(-gx * slope_scale, -gy * slope_scale, Float32(1.0)).normalized()
        var idx = y * w + x
        nx_buf[unsafe_offset=idx] = nv.x
        ny_buf[unsafe_offset=idx] = nv.y
        nz_buf[unsafe_offset=idx] = nv.z
        nrm_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int((nv.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((nv.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((nv.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
        )


struct _PbrHbaoBakeCtx(Copyable, ImplicitlyCopyable, Movable):
    var heights_ptr: Int
    var rough_ptr: Int
    var metal_ptr: Int
    var nx_ptr: Int
    var ny_ptr: Int
    var nz_ptr: Int
    var bent_px_ptr: Int
    var aux_px_ptr: Int
    var orm_px_ptr: Int
    var row_ao_ptr: Int
    var row_rb_ptr: Int
    var row_ra_ptr: Int
    var w: Int
    var h: Int
    var r_steps: Int
    var h_scale: Float32
    var has_rough: Bool
    var has_metal: Bool

    def __init__(out self):
        self.heights_ptr = 0
        self.rough_ptr = 0
        self.metal_ptr = 0
        self.nx_ptr = 0
        self.ny_ptr = 0
        self.nz_ptr = 0
        self.bent_px_ptr = 0
        self.aux_px_ptr = 0
        self.orm_px_ptr = 0
        self.row_ao_ptr = 0
        self.row_rb_ptr = 0
        self.row_ra_ptr = 0
        self.w = 0
        self.h = 0
        self.r_steps = 4
        self.h_scale = Float32(1.0)
        self.has_rough = False
        self.has_metal = False


def _pbr_hbao_micro_row_worker(ctx_addr: Int, y: Int):
    ref ctx = Pointer[_PbrHbaoBakeCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[]
    var w = ctx.w
    var h = ctx.h
    var r_steps = ctx.r_steps
    var h_scale = ctx.h_scale
    var heights = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.heights_ptr)
    var rough_in = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.rough_ptr)
    var metal_in = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.metal_ptr)
    var nx_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nx_ptr)
    var ny_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.ny_ptr)
    var nz_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.nz_ptr)
    var bent_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.bent_px_ptr)
    var aux_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.aux_px_ptr)
    var orm_px = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=ctx.orm_px_ptr)
    var row_ao = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.row_ao_ptr)
    var row_rb = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.row_rb_ptr)
    var row_ra = Pointer[Float32, MutAnyOrigin](unsafe_from_address=ctx.row_ra_ptr)
    var dir_x = StaticTuple[Int, 8](1, 1, 0, -1, -1, -1, 0, 1)
    var dir_y = StaticTuple[Int, 8](0, 1, 1, 1, 0, -1, -1, -1)
    var dir_len = StaticTuple[Float32, 8](
        Float32(1.0), Float32(1.4142135), Float32(1.0), Float32(1.4142135),
        Float32(1.0), Float32(1.4142135), Float32(1.0), Float32(1.4142135),
    )

    var ym = _wrap_mod(y - 1, h)
    var yp = _wrap_mod(y + 1, h)
    var sum_ao = Float32(0.0)
    var sum_rb = Float32(0.0)
    var sum_ra = Float32(0.0)
    for x in range(w):
        var idx = y * w + x
        var h_c = heights[unsafe_offset=idx]
        var vis_acc = Float32(0.0)
        var bent_x = Float32(0.0)
        var bent_y = Float32(0.0)
        var bent_z = Float32(0.0)
        for k in range(8):
            var dx = dir_x[k]
            var dy = dir_y[k]
            var step_d = dir_len[k]
            var max_sin = Float32(0.0)
            for s in range(1, r_steps + 1):
                var sx = _wrap_mod(x + dx * s, w)
                var sy = _wrap_mod(y + dy * s, h)
                var dh = (heights[unsafe_offset=sy * w + sx] - h_c) * h_scale
                if dh > Float32(0.0):
                    var dist = step_d * Float32(s)
                    var sin_el = dh / sqrt(dh * dh + dist * dist)
                    if sin_el > max_sin:
                        max_sin = sin_el
            var vis = Float32(1.0) - max_sin
            vis_acc += vis
            var inv_dl = Float32(1.0) / step_d
            bent_x += Float32(dx) * inv_dl * vis * Float32(0.35)
            bent_y += Float32(dy) * inv_dl * vis * Float32(0.35)
            bent_z += vis

        var ao = _clamp01(vis_acc / Float32(8.0))
        var bn = Vec3(
            bent_x + nx_buf[unsafe_offset=idx] * Float32(0.5),
            bent_y + ny_buf[unsafe_offset=idx] * Float32(0.5),
            max(Float32(0.1), bent_z / Float32(8.0) + nz_buf[unsafe_offset=idx] * Float32(0.5)),
        ).normalized()
        bent_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int((bn.x * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((bn.y * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
            Int((bn.z * Float32(0.5) + Float32(0.5)) * Float32(255.0) + Float32(0.5)),
        )

        var xm = _wrap_mod(x - 1, w)
        var xp = _wrap_mod(x + 1, w)
        var avg_nb = Float32(0.25) * (
            heights[unsafe_offset=y * w + xm]
            + heights[unsafe_offset=y * w + xp]
            + heights[unsafe_offset=ym * w + x]
            + heights[unsafe_offset=yp * w + x]
        )
        var curv = _clamp01(Float32(0.5) + (h_c - avg_nb) * Float32(6.0))
        var cavity = _clamp01(ao * Float32(0.65) + curv * Float32(0.35))
        aux_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int(_clamp01(h_c) * Float32(255.0) + Float32(0.5)),
            Int(curv * Float32(255.0) + Float32(0.5)),
            Int(cavity * Float32(255.0) + Float32(0.5)),
        )

        var mx = (
            nx_buf[unsafe_offset=idx] * Float32(4.0)
            + (nx_buf[unsafe_offset=y * w + xm] + nx_buf[unsafe_offset=y * w + xp] + nx_buf[unsafe_offset=ym * w + x] + nx_buf[unsafe_offset=yp * w + x]) * Float32(2.0)
            + (nx_buf[unsafe_offset=ym * w + xm] + nx_buf[unsafe_offset=ym * w + xp] + nx_buf[unsafe_offset=yp * w + xm] + nx_buf[unsafe_offset=yp * w + xp])
        ) * Float32(0.0625)
        var my = (
            ny_buf[unsafe_offset=idx] * Float32(4.0)
            + (ny_buf[unsafe_offset=y * w + xm] + ny_buf[unsafe_offset=y * w + xp] + ny_buf[unsafe_offset=ym * w + x] + ny_buf[unsafe_offset=yp * w + x]) * Float32(2.0)
            + (ny_buf[unsafe_offset=ym * w + xm] + ny_buf[unsafe_offset=ym * w + xp] + ny_buf[unsafe_offset=yp * w + xm] + ny_buf[unsafe_offset=yp * w + xp])
        ) * Float32(0.0625)
        var mz = (
            nz_buf[unsafe_offset=idx] * Float32(4.0)
            + (nz_buf[unsafe_offset=y * w + xm] + nz_buf[unsafe_offset=y * w + xp] + nz_buf[unsafe_offset=ym * w + x] + nz_buf[unsafe_offset=yp * w + x]) * Float32(2.0)
            + (nz_buf[unsafe_offset=ym * w + xm] + nz_buf[unsafe_offset=ym * w + xp] + nz_buf[unsafe_offset=yp * w + xm] + nz_buf[unsafe_offset=yp * w + xp])
        ) * Float32(0.0625)
        var n_len = max(Float32(0.25), min(Float32(1.0), sqrt(mx * mx + my * my + mz * mz)))
        var toksvig_var = (Float32(1.0) - n_len) / n_len

        var r_base = _clamp01(rough_in[unsafe_offset=idx] if ctx.has_rough else Float32(0.5))
        var alpha = r_base * r_base
        var alpha_aa = min(Float32(1.0), sqrt(alpha * alpha + toksvig_var * Float32(0.5)))
        var r_aa = _clamp01(sqrt(alpha_aa))
        var met = _clamp01(metal_in[unsafe_offset=idx] if ctx.has_metal else Float32(0.0))

        orm_px[unsafe_offset=idx] = _pack_argb(
            255,
            Int(ao * Float32(255.0) + Float32(0.5)),
            Int(r_aa * Float32(255.0) + Float32(0.5)),
            Int(met * Float32(255.0) + Float32(0.5)),
        )
        sum_ao += ao
        sum_rb += r_base
        sum_ra += r_aa
    row_ao[unsafe_offset=y] = sum_ao
    row_rb[unsafe_offset=y] = sum_rb
    row_ra[unsafe_offset=y] = sum_ra


def bake_periodic_pbr_maps_parallel(
    albedo: TexCanvas,
    heights: List[Float32],
    roughness_map: List[Float32],
    metallic_map: List[Float32],
    real_world_size_m: Float32 = Float32(1.0),
    bump_scale_m: Float32 = Float32(0.035),
    hbao_radius_px: Int = 6,
    material_id: String = "custom",
) -> PeriodicPbrSet:
    """JobPool scanline-parallelized Normal, 8-Azimuth HBAO, Bent Normal, Curvature/Cavity & Toksvig-AA ORM baker."""
    var w = albedo.width
    var h = albedo.height
    var n = w * h
    if w <= 0 or h <= 0 or len(heights) < n:
        return bake_periodic_pbr_maps(
            albedo, heights, roughness_map, metallic_map, real_world_size_m, bump_scale_m, hbao_radius_px, material_id
        )
    var out = PeriodicPbrSet(w, h, material_id, real_world_size_m)
    out.albedo = albedo.copy()
    out.albedo.map_kind = TEX_KIND_ALBEDO
    out.heights = heights.copy()

    var pixel_size_m = max(Float32(1.0e-4), real_world_size_m / Float32(max(w, h)))
    var slope_scale = bump_scale_m / (Float32(8.0) * pixel_size_m)
    var nx_buf = List[Float32](length=n, fill=Float32(0.0))
    var ny_buf = List[Float32](length=n, fill=Float32(0.0))
    var nz_buf = List[Float32](length=n, fill=Float32(1.0))

    var pool = JobPool()
    var n_ctx = _PbrNormalBakeCtx()
    n_ctx.heights_ptr = Int(out.heights.unsafe_ptr())
    n_ctx.nx_ptr = Int(nx_buf.unsafe_ptr())
    n_ctx.ny_ptr = Int(ny_buf.unsafe_ptr())
    n_ctx.nz_ptr = Int(nz_buf.unsafe_ptr())
    n_ctx.normal_px_ptr = Int(out.normal.pixels.unsafe_ptr())
    n_ctx.w = w
    n_ctx.h = h
    n_ctx.slope_scale = slope_scale
    run_parallel_ctx(pool, h, n_ctx, _pbr_sobel_normal_row_worker)

    var row_ao = List[Float32](length=h, fill=Float32(0.0))
    var row_rb = List[Float32](length=h, fill=Float32(0.0))
    var row_ra = List[Float32](length=h, fill=Float32(0.0))
    var rough_copy = roughness_map.copy()
    var metal_copy = metallic_map.copy()
    var h_ctx = _PbrHbaoBakeCtx()
    h_ctx.heights_ptr = Int(out.heights.unsafe_ptr())
    h_ctx.rough_ptr = Int(rough_copy.unsafe_ptr()) if len(rough_copy) >= n else 0
    h_ctx.metal_ptr = Int(metal_copy.unsafe_ptr()) if len(metal_copy) >= n else 0
    h_ctx.nx_ptr = Int(nx_buf.unsafe_ptr())
    h_ctx.ny_ptr = Int(ny_buf.unsafe_ptr())
    h_ctx.nz_ptr = Int(nz_buf.unsafe_ptr())
    h_ctx.bent_px_ptr = Int(out.bent_normal.pixels.unsafe_ptr())
    h_ctx.aux_px_ptr = Int(out.aux.pixels.unsafe_ptr())
    h_ctx.orm_px_ptr = Int(out.orm.pixels.unsafe_ptr())
    h_ctx.row_ao_ptr = Int(row_ao.unsafe_ptr())
    h_ctx.row_rb_ptr = Int(row_rb.unsafe_ptr())
    h_ctx.row_ra_ptr = Int(row_ra.unsafe_ptr())
    h_ctx.w = w
    h_ctx.h = h
    h_ctx.r_steps = max(2, min(16, hbao_radius_px))
    h_ctx.h_scale = bump_scale_m / pixel_size_m
    h_ctx.has_rough = len(rough_copy) >= n
    h_ctx.has_metal = len(metal_copy) >= n
    run_parallel_ctx(pool, h, h_ctx, _pbr_hbao_micro_row_worker)

    # Keep temporary buffers alive until JobPool scanlines finish
    _ = nx_buf^
    _ = ny_buf^
    _ = nz_buf^
    _ = rough_copy^
    _ = metal_copy^

    var ao_sum = Float32(0.0)
    var rb_sum = Float32(0.0)
    var ra_sum = Float32(0.0)
    for y in range(h):
        ao_sum += row_ao[y]
        rb_sum += row_rb[y]
        ra_sum += row_ra[y]
    var inv_n = Float32(1.0) / Float32(max(1, n))
    out.mean_ao = ao_sum * inv_n
    out.mean_roughness_before_aa = rb_sum * inv_n
    out.mean_roughness_after_aa = ra_sum * inv_n
    out.seam = verify_periodic_seam(out.albedo, out.heights)
    return out^


def synthesize_atlas_material(
    material_id: String,
    resolution: Int = 128,
    seed: UInt32 = 101,
) -> PeriodicPbrSet:
    """Synthesizes any of the 50 Agent PBR Atlas materials with zero wrap seams (row-parallelized via `JobPool`)."""
    var base_cat = get_pbr_catalog()
    for i in range(len(base_cat)):
        if base_cat[i].id == material_id:
            return synthesize_catalog_material(material_id, resolution, seed)

    var ext = _extended_atlas_specs()
    var spec_idx = -1
    for i in range(len(ext)):
        if ext[i].id == material_id:
            spec_idx = i
            break
    if spec_idx < 0:
        return synthesize_catalog_material(material_id, resolution, seed)

    var sp_copy = ext[spec_idx].copy()
    var res = max(16, min(1024, resolution))
    var n = res * res
    var albedo = TexCanvas(res, res, 0xFF808080)
    albedo.map_kind = TEX_KIND_ALBEDO
    var heights = List[Float32](length=n, fill=Float32(0.5))
    var roughs = List[Float32](length=n, fill=sp_copy.base_roughness)
    var metals = List[Float32](length=n, fill=sp_copy.base_metallic)

    var ctx = _PbrAtlasCtx()
    ctx.spec_addr = Int(Pointer(to=sp_copy))
    ctx.out_albedo = Int(albedo.pixels.unsafe_ptr())
    ctx.out_albedo_heights = Int(albedo.heights.unsafe_ptr())
    ctx.out_heights = Int(heights.unsafe_ptr())
    ctx.out_roughs = Int(roughs.unsafe_ptr())
    ctx.out_metals = Int(metals.unsafe_ptr())
    ctx.res = res
    ctx.seed = seed

    var pool = JobPool()
    run_parallel_ctx(pool, res, ctx, _pbr_atlas_row_worker)

    var out_size = sp_copy.real_world_size_m
    var out_bump = sp_copy.bump_scale_m
    var out_id = sp_copy.id
    _ = sp_copy^
    return bake_periodic_pbr_maps_parallel(
        albedo,
        heights,
        roughs,
        metals,
        out_size,
        out_bump,
        max(3, res // 24),
        out_id,
    )


# ---------------------------------------------------------------------------
# CI-Ready Physical PBR Verification Gate
# ---------------------------------------------------------------------------


struct PbrVerifyReport(Copyable, Movable):
    var material_id: String
    var width: Int
    var height: Int
    var seam_ok: Bool
    var finite_ok: Bool
    var normals_unit_ok: Bool
    var albedo_physical_ok: Bool
    var orm_valid_ok: Bool
    var saa_monotonic_ok: Bool
    var max_normal_len_err: Float32
    var dielectric_oob_fraction: Float32
    var height_seam_ratio: Float32
    var albedo_seam_ratio: Float32
    var passed: Bool
    var issues: List[String]

    def __init__(out self):
        self.material_id = ""
        self.width = 0
        self.height = 0
        self.seam_ok = False
        self.finite_ok = False
        self.normals_unit_ok = False
        self.albedo_physical_ok = False
        self.orm_valid_ok = False
        self.saa_monotonic_ok = False
        self.max_normal_len_err = Float32(0.0)
        self.dielectric_oob_fraction = Float32(0.0)
        self.height_seam_ratio = Float32(0.0)
        self.albedo_seam_ratio = Float32(0.0)
        self.passed = False
        self.issues = List[String]()


def verify_pbr_set(pbr: PeriodicPbrSet) -> PbrVerifyReport:
    """Runs full CI verification over seamlessness, normal validity, physical albedo, and ORM."""
    var rep = PbrVerifyReport()
    rep.material_id = pbr.material_id
    rep.width = pbr.albedo.width
    rep.height = pbr.albedo.height
    var n = rep.width * rep.height

    rep.seam_ok = pbr.seam.passed
    rep.height_seam_ratio = pbr.seam.height_seam_ratio
    rep.albedo_seam_ratio = pbr.seam.albedo_seam_ratio
    if not rep.seam_ok:
        rep.issues.append("Periodic wrap seam exceeded tolerance.")

    rep.finite_ok = (
        isfinite(pbr.mean_ao)
        and isfinite(pbr.mean_roughness_before_aa)
        and isfinite(pbr.mean_roughness_after_aa)
        and len(pbr.heights) == n
    )
    if rep.finite_ok:
        for i in range(n):
            if not isfinite(pbr.heights[i]):
                rep.finite_ok = False
                break
    if not rep.finite_ok:
        rep.issues.append("Non-finite height or summary statistic detected.")

    var max_n_err = Float32(0.0)
    var bad_z = 0
    var dielectric_cnt = 0
    var dielectric_oob = 0
    var orm_bad = 0

    for i in range(n):
        # Tangent-space normal unit-length check
        var npx = pbr.normal.pixels[i]
        var nx = Float32((npx >> UInt32(16)) & UInt32(0xFF)) / Float32(127.5) - Float32(1.0)
        var ny = Float32((npx >> UInt32(8)) & UInt32(0xFF)) / Float32(127.5) - Float32(1.0)
        var nz = Float32(npx & UInt32(0xFF)) / Float32(127.5) - Float32(1.0)
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        var nerr = abs(nl - Float32(1.0))
        if nerr > max_n_err:
            max_n_err = nerr
        if nz <= Float32(0.0):
            bad_z += 1

        # ORM & physical dielectric albedo bounds check (sRGB 20..248)
        var opx = pbr.orm.pixels[i]
        var ao_u8 = Int((opx >> UInt32(16)) & UInt32(0xFF))
        var r_u8 = Int((opx >> UInt32(8)) & UInt32(0xFF))
        var m_u8 = Int(opx & UInt32(0xFF))
        if ao_u8 == 0 and r_u8 == 0:
            orm_bad += 1
        if m_u8 < 64:
            dielectric_cnt += 1
            var apx = pbr.albedo.pixels[i]
            var ar = Int((apx >> UInt32(16)) & UInt32(0xFF))
            var ag = Int((apx >> UInt32(8)) & UInt32(0xFF))
            var ab = Int(apx & UInt32(0xFF))
            var luma = (ar * 213 + ag * 715 + ab * 72) // 1000
            if luma < 18 or luma > 248:
                dielectric_oob += 1

    rep.max_normal_len_err = max_n_err
    rep.normals_unit_ok = max_n_err < Float32(0.08) and bad_z == 0
    if not rep.normals_unit_ok:
        rep.issues.append("Tangent normals failed unit-length or +Z orientation check.")

    rep.dielectric_oob_fraction = Float32(dielectric_oob) / Float32(max(1, dielectric_cnt))
    rep.albedo_physical_ok = rep.dielectric_oob_fraction <= Float32(0.05)
    if not rep.albedo_physical_ok:
        rep.issues.append("More than 5% of dielectric albedo pixels fell outside calibrated sRGB [18, 248].")

    rep.orm_valid_ok = orm_bad == 0 and pbr.mean_ao > Float32(0.05) and pbr.mean_ao <= Float32(1.0)
    if not rep.orm_valid_ok:
        rep.issues.append("ORM map failed AO/roughness validity bounds.")

    rep.saa_monotonic_ok = pbr.mean_roughness_after_aa + Float32(0.002) >= pbr.mean_roughness_before_aa
    if not rep.saa_monotonic_ok:
        rep.issues.append("Toksvig specular AA roughness did not stay monotonic.")

    rep.passed = (
        rep.seam_ok
        and rep.finite_ok
        and rep.normals_unit_ok
        and rep.albedo_physical_ok
        and rep.orm_valid_ok
        and rep.saa_monotonic_ok
    )
    return rep^


# ---------------------------------------------------------------------------
# Agent Atlas Search, Object Recommendation & `llms.txt` Export
# ---------------------------------------------------------------------------


def search_pbr_atlas(query: String, limit: Int = 8) -> List[PbrMaterialSpec]:
    """Ranks all 50 atlas materials by token matches across id, category, objects, and notes."""
    var all_specs = get_pbr_atlas()
    var q_low = _to_lower_ascii(query)
    var scores = List[Int](length=len(all_specs), fill=0)
    for i in range(len(all_specs)):
        ref sp = all_specs[i]
        var sc = 0
        if _to_lower_ascii(sp.id) == q_low:
            sc += 100
        if _contains_ci(sp.id, q_low):
            sc += 40
        if _contains_ci(sp.category, q_low):
            sc += 25
        if _contains_ci(sp.best_objects, q_low):
            sc += 30
        if _contains_ci(sp.recommended_weathering, q_low):
            sc += 10
        if _contains_ci(sp.pairs_well_with, q_low):
            sc += 8
        if _contains_ci(sp.avoid_objects, q_low):
            sc -= 20
        scores[i] = sc

    var out = List[PbrMaterialSpec]()
    var used = List[Bool](length=len(all_specs), fill=False)
    var cap = max(1, min(limit, len(all_specs)))
    for _ in range(cap):
        var best_i = -1
        var best_s = 0
        for i in range(len(all_specs)):
            if not used[i] and scores[i] > best_s:
                best_s = scores[i]
                best_i = i
        if best_i < 0:
            break
        used[best_i] = True
        out.append(all_specs[best_i].copy())
    return out^


def recommend_pbr_for_object(
    object_name: String,
    environment: String = "",
    limit: Int = 5,
) -> List[PbrMaterialSpec]:
    """Recommends physically appropriate PBR materials for a scene object and environment."""
    var all_specs = get_pbr_atlas()
    var obj_l = _to_lower_ascii(object_name)
    var env_l = _to_lower_ascii(environment)
    var scores = List[Int](length=len(all_specs), fill=0)

    for i in range(len(all_specs)):
        ref sp = all_specs[i]
        var sc = 0
        if _contains_ci(sp.best_objects, obj_l):
            sc += 50
        if _contains_ci(sp.id, obj_l):
            sc += 30
        if _contains_ci(sp.category, obj_l):
            sc += 20
        if _contains_ci(sp.avoid_objects, obj_l):
            sc -= 40
        if env_l.byte_length() > 0:
            if _contains_ci(sp.best_objects, env_l) or _contains_ci(sp.category, env_l):
                sc += 15
            if _contains_ci(sp.avoid_objects, env_l):
                sc -= 25
        scores[i] = sc

    var out = List[PbrMaterialSpec]()
    var used = List[Bool](length=len(all_specs), fill=False)
    var cap = max(1, min(limit, len(all_specs)))
    for _ in range(cap):
        var best_i = -1
        var best_s = 0
        for i in range(len(all_specs)):
            if not used[i] and scores[i] > best_s:
                best_s = scores[i]
                best_i = i
        if best_i < 0:
            break
        used[best_i] = True
        out.append(all_specs[best_i].copy())
    return out^


def export_pbr_atlas_llms_txt() -> String:
    """Emits an agent-ready `llms.txt` manifest describing all 50 calibrated Flint PBR materials."""
    var specs = get_pbr_atlas()
    var out = String(
        "# Flint Engine v5 — Exact-Periodic Agent PBR Material Atlas\n\n"
        + "> " + String(len(specs)) + " physically calibrated, zero-seam procedural PBR materials.\n"
        + "> CLI: `flint pbr synth <id> --size 512 --weather-preset aged --out ./out`\n"
        + "> Blend: `flint pbr blend <a> <b> --mode height --factor 0.45 --out ./out`\n\n"
        + "## Materials\n"
    )
    for i in range(len(specs)):
        ref sp = specs[i]
        out += (
            "- **" + sp.id + "** (`" + sp.category + "`): "
            + "tile=" + String(Float64(sp.real_world_size_m)) + "m"
            + ", proj=" + sp.projection
            + ", rough=" + String(Float64(sp.base_roughness))
            + ", metal=" + String(Float32(sp.base_metallic))
            + " | best: " + sp.best_objects
            + " | avoid: " + sp.avoid_objects
            + " | pairs: " + sp.pairs_well_with + "\n"
        )
    return out


# ---------------------------------------------------------------------------
# Multi-Map PNG & JSON Spec Card Exporter
# ---------------------------------------------------------------------------


def _write_canvas_png(path: String, canvas: TexCanvas, alpha: Bool = False) -> Bool:
    var px = canvas.pixels.copy()
    var png = encode_png(px, canvas.width, canvas.height, software="Flint-HyPBR", alpha=alpha)
    return write_file_durable(path, png)


def _write_text_durable(path: String, text: String) -> Bool:
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def export_pbr_bundle(
    pbr: PeriodicPbrSet,
    out_dir: String,
    has_weather_mask: Bool = False,
    weather_mask: TexCanvas = TexCanvas(1, 1, 0),
) -> Tuple[Bool, Int]:
    """Writes seamless PNG maps (`albedo`, `normal_gl`, `normal_dx`, `orm`, `height`, `bent_normal`, `aux`, optional `weather_mask`) + `material.json`."""
    _ = make_dirs(out_dir)
    var w = pbr.albedo.width
    var h = pbr.albedo.height
    var n = w * h

    # Build DirectX-flipped normal map (invert green channel) and grayscale height canvas
    var normal_dx = TexCanvas(w, h, 0xFF8080FF)
    var height_cv = TexCanvas(w, h, 0xFF808080)
    for i in range(n):
        var np = pbr.normal.pixels[i]
        var r = Int((np >> UInt32(16)) & UInt32(0xFF))
        var g = 255 - Int((np >> UInt32(8)) & UInt32(0xFF))
        var b = Int(np & UInt32(0xFF))
        normal_dx.pixels[i] = _pack_argb(255, r, g, b)
        var hv = Int(_clamp01(pbr.heights[i]) * Float32(255.0) + Float32(0.5))
        height_cv.pixels[i] = _pack_argb(255, hv, hv, hv)

    var written = 0
    var ok = True
    if _write_canvas_png(out_dir + "/albedo.png", pbr.albedo, False):
        written += 1
    else:
        ok = False
    if _write_canvas_png(out_dir + "/normal_gl.png", pbr.normal, False):
        written += 1
    else:
        ok = False
    if _write_canvas_png(out_dir + "/normal_dx.png", normal_dx, False):
        written += 1
    else:
        ok = False
    if _write_canvas_png(out_dir + "/orm.png", pbr.orm, False):
        written += 1
    else:
        ok = False
    if _write_canvas_png(out_dir + "/height.png", height_cv, False):
        written += 1
    else:
        ok = False
    if _write_canvas_png(out_dir + "/bent_normal.png", pbr.bent_normal, False):
        written += 1
    else:
        ok = False
    if _write_canvas_png(out_dir + "/aux.png", pbr.aux, False):
        written += 1
    else:
        ok = False
    if has_weather_mask:
        if _write_canvas_png(out_dir + "/weather_mask.png", weather_mask, True):
            written += 1
        else:
            ok = False

    var vrep = verify_pbr_set(pbr)
    var meta = (
        '{"material_id":' + json_quote(pbr.material_id)
        + ',"width":' + String(w)
        + ',"height":' + String(h)
        + ',"real_world_size_m":' + String(Float64(pbr.real_world_size_m))
        + ',"mean_ao":' + String(Float64(pbr.mean_ao))
        + ',"mean_roughness_before_aa":' + String(Float64(pbr.mean_roughness_before_aa))
        + ',"mean_roughness_after_aa":' + String(Float64(pbr.mean_roughness_after_aa))
        + ',"verified":' + ("true" if vrep.passed else "false")
        + ',"maps":{"albedo":"albedo.png","normal_gl":"normal_gl.png","normal_dx":"normal_dx.png","orm":"orm.png","height":"height.png","bent_normal":"bent_normal.png","aux":"aux.png"'
        + (',"weather_mask":"weather_mask.png"' if has_weather_mask else "") + "}}\n"
    )
    if _write_text_durable(out_dir + "/material.json", meta):
        written += 1
    else:
        ok = False
    return (ok, written)


# ---------------------------------------------------------------------------
# StageMaterial / RenderWorld Adapter (`PeriodicPbrSet -> StageMaterial`)
# ---------------------------------------------------------------------------


def _infer_pbr_optical_defaults(
    material_id: String,
    ior_in: Float32,
    projection_in: String,
    sheen_in: Float32,
    subsurface_in: Float32,
    iridescence_in: Float32,
) -> Tuple[Float32, String, Float32, Float32, Float32]:
    var out_ior = ior_in
    var out_proj = projection_in
    var out_sheen = sheen_in
    var out_sss = subsurface_in
    var out_irid = iridescence_in
    if material_id.byte_length() > 0:
        var specs = get_pbr_atlas()
        for i in range(len(specs)):
            if specs[i].id == material_id:
                if out_ior <= Float32(0.0):
                    out_ior = specs[i].ior
                if out_proj.byte_length() == 0:
                    out_proj = specs[i].projection
                var cat = _to_lower_ascii(specs[i].category)
                if out_sheen <= Float32(0.0) and (cat == "fabric" or cat == "textile" or _contains_ci(material_id, "velvet") or _contains_ci(material_id, "cloth") or _contains_ci(material_id, "brocade")):
                    out_sheen = Float32(0.45)
                if out_sss <= Float32(0.0) and (cat == "organic" or cat == "foliage" or _contains_ci(material_id, "marble") or _contains_ci(material_id, "wax") or _contains_ci(material_id, "jade")):
                    out_sss = Float32(0.28)
                break
        if out_irid <= Float32(0.0) and (_contains_ci(material_id, "iridesc") or _contains_ci(material_id, "opal") or _contains_ci(material_id, "thinfilm") or _contains_ci(material_id, "soap")):
            out_irid = Float32(0.85)
    if out_ior <= Float32(0.0):
        out_ior = Float32(1.5)
    if out_proj.byte_length() == 0:
        out_proj = String("uv")
    return (out_ior, out_proj, out_sheen, out_sss, out_irid)


def _weather_mask_mean_wet(px: List[UInt32]) -> Float32:
    if len(px) == 0:
        return Float32(0.0)
    var acc = Float32(0.0)
    for i in range(len(px)):
        acc += Float32(px[i] & UInt32(0xFF)) / Float32(255.0)
    return acc / Float32(len(px))


def make_stage_material_from_pbr(
    pbr: PeriodicPbrSet,
    tint: Vec3 = Vec3(1.0, 1.0, 1.0),
    roughness_scale: Float32 = 1.0,
    metallic_scale: Float32 = 1.0,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
    ior: Float32 = 0.0,
    projection: String = "",
    weather_mask_px: List[UInt32] = List[UInt32](),
    weather_mask_w: Int = 0,
    weather_mask_h: Int = 0,
    wetness: Float32 = 0.0,
    sheen: Float32 = 0.0,
    subsurface: Float32 = 0.0,
    iridescence: Float32 = 0.0,
) -> StageMaterial:
    """Adapts a synthesized/weathered/blended `PeriodicPbrSet` into a `StageMaterial`, forwarding
    albedo, normal, ORM, `bent_normal`, `aux` (height/curvature/cavity), `heights`, optional
    `weather_mask`, and physical optical metadata (`ior`, `projection`, `MAT_FLAG_*`)."""
    var safe_tint = Vec3(
        _clamp01(tint.x) if isfinite(tint.x) else Float32(1.0),
        _clamp01(tint.y) if isfinite(tint.y) else Float32(1.0),
        _clamp01(tint.z) if isfinite(tint.z) else Float32(1.0),
    )
    var safe_rgh = max(
        Float32(0.04),
        min(Float32(1.0), roughness_scale if isfinite(roughness_scale) else Float32(1.0)),
    )
    var safe_met = _clamp01(metallic_scale if isfinite(metallic_scale) else Float32(1.0))
    var mat = StageMaterial.pbr(
        color=safe_tint,
        roughness=safe_rgh,
        metallic=safe_met,
        clearcoat=clearcoat,
        opacity=opacity,
    )
    if pbr.albedo.width > 0 and pbr.albedo.height > 0 and len(pbr.albedo.pixels) >= pbr.albedo.width * pbr.albedo.height:
        mat.pending_albedo_px = pbr.albedo.pixels.copy()
        mat.pending_albedo_w = pbr.albedo.width
        mat.pending_albedo_h = pbr.albedo.height
    if pbr.normal.width > 0 and pbr.normal.height > 0 and len(pbr.normal.pixels) >= pbr.normal.width * pbr.normal.height:
        mat.pending_normal_px = pbr.normal.pixels.copy()
        mat.pending_normal_w = pbr.normal.width
        mat.pending_normal_h = pbr.normal.height
    if pbr.orm.width > 0 and pbr.orm.height > 0 and len(pbr.orm.pixels) >= pbr.orm.width * pbr.orm.height:
        mat.pending_orm_px = pbr.orm.pixels.copy()
        mat.pending_orm_w = pbr.orm.width
        mat.pending_orm_h = pbr.orm.height
    if pbr.bent_normal.width > 0 and pbr.bent_normal.height > 0 and len(pbr.bent_normal.pixels) >= pbr.bent_normal.width * pbr.bent_normal.height:
        mat.pending_bent_normal_px = pbr.bent_normal.pixels.copy()
        mat.pending_bent_normal_w = pbr.bent_normal.width
        mat.pending_bent_normal_h = pbr.bent_normal.height
    if pbr.aux.width > 0 and pbr.aux.height > 0 and len(pbr.aux.pixels) >= pbr.aux.width * pbr.aux.height:
        mat.pending_aux_px = pbr.aux.pixels.copy()
        mat.pending_aux_w = pbr.aux.width
        mat.pending_aux_h = pbr.aux.height
    if len(pbr.heights) > 0 and pbr.albedo.width > 0 and pbr.albedo.height > 0:
        mat.pending_heights = pbr.heights.copy()
        mat.pending_heights_w = pbr.albedo.width
        mat.pending_heights_h = pbr.albedo.height
    var eff_wet = wetness
    if weather_mask_w > 0 and weather_mask_h > 0 and len(weather_mask_px) >= weather_mask_w * weather_mask_h:
        mat.pending_weather_mask_px = weather_mask_px.copy()
        mat.pending_weather_mask_w = weather_mask_w
        mat.pending_weather_mask_h = weather_mask_h
        eff_wet = max(eff_wet, _weather_mask_mean_wet(weather_mask_px))
    var opt = _infer_pbr_optical_defaults(pbr.material_id, ior, projection, sheen, subsurface, iridescence)
    mat.apply_pbr_physical_metadata(
        ior=opt[0],
        projection=opt[1],
        wetness=eff_wet,
        sheen=opt[2],
        subsurface=opt[3],
        iridescence=opt[4],
    )
    return mat^


def make_stage_material_from_weathered_pbr(
    weathered: WeatheredPbrResult,
    tint: Vec3 = Vec3(1.0, 1.0, 1.0),
    roughness_scale: Float32 = 1.0,
    metallic_scale: Float32 = 1.0,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
    ior: Float32 = 0.0,
    projection: String = "",
) -> StageMaterial:
    """Adapts a `WeatheredPbrResult` into a `StageMaterial`, preserving `weather_mask`, `bent_normal`, `aux`, `heights`, and wetness flags."""
    return make_stage_material_from_pbr(
        weathered.pbr,
        tint=tint,
        roughness_scale=roughness_scale,
        metallic_scale=metallic_scale,
        clearcoat=clearcoat,
        opacity=opacity,
        ior=ior,
        projection=projection,
        weather_mask_px=weathered.weather_mask.pixels,
        weather_mask_w=weathered.weather_mask.width,
        weather_mask_h=weathered.weather_mask.height,
        wetness=weathered.mean_wet,
    )


def make_stage_material_from_pbr[T: TextureUploadTarget](
    pbr: PeriodicPbrSet,
    mut target: T,
    tint: Vec3 = Vec3(1.0, 1.0, 1.0),
    roughness_scale: Float32 = 1.0,
    metallic_scale: Float32 = 1.0,
    clearcoat: Float32 = 0.0,
    opacity: Float32 = 1.0,
    generate_mips: Bool = True,
    ior: Float32 = 0.0,
    projection: String = "",
    weather_mask_px: List[UInt32] = List[UInt32](),
    weather_mask_w: Int = 0,
    weather_mask_h: Int = 0,
    wetness: Float32 = 0.0,
    sheen: Float32 = 0.0,
    subsurface: Float32 = 0.0,
    iridescence: Float32 = 0.0,
) -> StageMaterial:
    """Uploads `PeriodicPbrSet` albedo, normal, ORM, and bent-normal maps into `target` and returns a GPU-bound `StageMaterial`."""
    var safe_tint = Vec3(
        _clamp01(tint.x) if isfinite(tint.x) else Float32(1.0),
        _clamp01(tint.y) if isfinite(tint.y) else Float32(1.0),
        _clamp01(tint.z) if isfinite(tint.z) else Float32(1.0),
    )
    var safe_rgh = max(
        Float32(0.04),
        min(Float32(1.0), roughness_scale if isfinite(roughness_scale) else Float32(1.0)),
    )
    var safe_met = _clamp01(metallic_scale if isfinite(metallic_scale) else Float32(1.0))
    var mat = StageMaterial.pbr(
        color=safe_tint,
        roughness=safe_rgh,
        metallic=safe_met,
        clearcoat=clearcoat,
        opacity=opacity,
    )
    var alb_slot = pbr.albedo.upload_albedo(target, srgb=True, generate_mips=generate_mips)
    var nrm_slot = pbr.normal.upload_normal(target, generate_mips=generate_mips)
    var orm_slot = pbr.orm.upload_orm(target, generate_mips=generate_mips)
    if alb_slot >= 0 and alb_slot <= 254:
        mat.asset.set_albedo_slot(alb_slot)
    if nrm_slot >= 0 and nrm_slot <= 254:
        mat.asset.set_normal_slot(nrm_slot)
    if orm_slot >= 0 and orm_slot <= 254:
        mat.asset.set_orm_slot(orm_slot)
    if pbr.bent_normal.width > 0 and pbr.bent_normal.height > 0 and len(pbr.bent_normal.pixels) >= pbr.bent_normal.width * pbr.bent_normal.height:
        mat.pending_bent_normal_px = pbr.bent_normal.pixels.copy()
        mat.pending_bent_normal_w = pbr.bent_normal.width
        mat.pending_bent_normal_h = pbr.bent_normal.height
        var bn_slot = target.upload_procedural_texture(
            pbr.bent_normal.pixels,
            pbr.bent_normal.width,
            pbr.bent_normal.height,
            3,
            srgb=False,
            generate_mips=generate_mips,
        )
        if bn_slot >= 0:
            mat.asset.set_bent_normal_slot(bn_slot)
    if pbr.aux.width > 0 and pbr.aux.height > 0 and len(pbr.aux.pixels) >= pbr.aux.width * pbr.aux.height:
        mat.pending_aux_px = pbr.aux.pixels.copy()
        mat.pending_aux_w = pbr.aux.width
        mat.pending_aux_h = pbr.aux.height
        var aux_slot = target.upload_procedural_texture(
            pbr.aux.pixels,
            pbr.aux.width,
            pbr.aux.height,
            4,
            srgb=False,
            generate_mips=generate_mips,
        )
        if aux_slot >= 0:
            mat.asset.set_aux_slot(aux_slot)
    if len(pbr.heights) > 0 and pbr.albedo.width > 0 and pbr.albedo.height > 0:
        mat.pending_heights = pbr.heights.copy()
        mat.pending_heights_w = pbr.albedo.width
        mat.pending_heights_h = pbr.albedo.height
        var n_h = pbr.albedo.width * pbr.albedo.height
        if len(pbr.heights) >= n_h:
            var h_px = List[UInt32](capacity=n_h)
            for i in range(n_h):
                var hv = _clamp01(pbr.heights[i])
                var u = UInt32(Int(hv * Float32(255.0) + Float32(0.5))) & UInt32(0xFF)
                h_px.append(UInt32(0xFF000000) | (u << UInt32(16)) | (u << UInt32(8)) | u)
            var h_slot = target.upload_procedural_texture(
                h_px,
                pbr.albedo.width,
                pbr.albedo.height,
                5,
                srgb=False,
                generate_mips=generate_mips,
            )
            if h_slot >= 0:
                mat.asset.set_height_slot(h_slot)
    var eff_wet = wetness
    if weather_mask_w > 0 and weather_mask_h > 0 and len(weather_mask_px) >= weather_mask_w * weather_mask_h:
        mat.pending_weather_mask_px = weather_mask_px.copy()
        mat.pending_weather_mask_w = weather_mask_w
        mat.pending_weather_mask_h = weather_mask_h
        eff_wet = max(eff_wet, _weather_mask_mean_wet(weather_mask_px))
        var wm_slot = target.upload_procedural_texture(
            weather_mask_px,
            weather_mask_w,
            weather_mask_h,
            6,
            srgb=False,
            generate_mips=generate_mips,
        )
        if wm_slot >= 0:
            mat.asset.set_weather_mask_slot(wm_slot)
    var opt = _infer_pbr_optical_defaults(pbr.material_id, ior, projection, sheen, subsurface, iridescence)
    mat.apply_pbr_physical_metadata(
        ior=opt[0],
        projection=opt[1],
        wetness=eff_wet,
        sheen=opt[2],
        subsurface=opt[3],
        iridescence=opt[4],
    )
    return mat^
