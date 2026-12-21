"""Flint Studio Curated CC0 Hero Prop, Foliage & Material Library (`flint.studio.hero_library`).

Provides a zero-external-asset, 100% Pure-Mojo 1.2 curated catalog of CC0 assets across
three categories:
  - `"prop"`: Architectural & street kits (`arch_kit`), Catmull-Clark SubD vehicles &
    primordial showcase forms (`subd_showcase`, `subd.creased_subdivide`), and inline SDF
    solid modeling recipes (`model_recipe` + `sdf.contour_sdf`).
  - `"foliage"`: Multi-part botanical trees, grass tufts, hedges & shrubs (`foliage`),
    space-colonization living trees & climbing vines (`botany`), and radial reference ferns
    (`reference_fern` backed by synthesized pure-Mojo `NativeImage` silhouettes).
  - `"material"`: All 50 physically calibrated seamless PBR materials (`pbr_atlas`).

NOTE: Must NOT import `studio_app.mojo` to avoid circular imports.
"""

from std.collections import List
from std.math import cos, isfinite, max, min, sin, sqrt
from flint.assets.image import NativeImage
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.arch_kit import (
    bake_cyber_billboard_512,
    build_colonnade_arcade_bay,
    build_facade_mullion_spandrel_grid,
    build_rooftop_hvac_chiller,
    build_rooftop_vtol_helipad_parts,
    build_street_bollard_and_grate_parts,
    build_street_traffic_cantilever_parts,
    build_transit_shelter_parts,
)
from flint.procedural.botany import (
    BotanyMeshOutput,
    BotanyTreeConfig,
    generate_climbing_vines,
    generate_living_tree,
)
from flint.procedural.foliage import (
    bake_conifer_needle_sprig_512,
    bake_fissured_bark_256,
    bake_oak_leaf_sprig_512,
    bake_palm_frond_512,
    build_botanical_oak,
    build_botanical_palm,
    build_botanical_pine,
    build_flowering_bush,
    build_grass_wildflower_tuft,
    build_manicured_hedge_and_planter,
    build_urban_ginkgo_tree,
)
from flint.procedural.model_recipe import parse_model_recipe
from flint.procedural.pbr_atlas import (
    get_pbr_atlas,
    make_stage_material_from_pbr,
    synthesize_atlas_material,
)
from flint.procedural.pbr_catalog import PbrMaterialSpec, PeriodicPbrSet
from flint.procedural.reference_fern import FernReference, build_reference_fern
from flint.procedural.sdf import SdfGraph, contour_sdf
from flint.procedural.subd import SubdCage, creased_subdivide
from flint.procedural.subd_showcase import (
    build_subd_coaster_car_parts,
    build_subd_spinner_hovercar_body_and_canopy,
    build_subd_supercar_body_and_glass,
    build_subd_traffic_vehicle_parts,
)
from flint.render.stage_material import StageMaterial


@fieldwise_init
struct HeroAssetEntry(Copyable, Movable):
    """Catalog metadata for a curated CC0 Hero Prop, Foliage, or PBR Material entry."""

    var id: String
    var uri: String
    var name: String
    var category: String
    var subcategory: String
    var license: String
    var tags: String
    var summary: String
    var builder_key: String
    var preview_rgb: Vec3
    var roughness: Float32
    var metallic: Float32


@fieldwise_init
struct HeroMeshPart(Copyable, Movable):
    """Instantiated mesh sub-part with optional baked procedural albedo & tangent-normal maps."""

    var name: String
    var mesh: NativeMesh
    var tex_tag: String
    var albedo_pixels: List[UInt32]
    var normal_pixels: List[Vec3]
    var tex_width: Int
    var tex_height: Int


@fieldwise_init
struct HeroMaterialData(Copyable, Movable):
    """Synthesized calibrated PBR material set and Tier-0 / Vulkan Studio adapter."""

    var spec: PbrMaterialSpec
    var pbr: PeriodicPbrSet
    var stage_mat: StageMaterial
    var tier0_color: Vec3
    var tier0_roughness: Float32
    var tier0_metallic: Float32


@fieldwise_init
struct HeroInstantiationResult(Copyable, Movable):
    """Unified output of `instantiate_hero_asset` across props, foliage, and PBR materials."""

    var ok: Bool
    var entry: HeroAssetEntry
    var parts: List[HeroMeshPart]
    var material: HeroMaterialData


def _empty_hero_entry() -> HeroAssetEntry:
    return HeroAssetEntry(
        "",
        "",
        "",
        "",
        "",
        "CC0",
        "",
        "",
        "",
        Vec3(0.5, 0.5, 0.5),
        Float32(0.5),
        Float32(0.0),
    )


def _empty_pbr_spec() -> PbrMaterialSpec:
    return PbrMaterialSpec(
        "",
        "",
        Float32(1.0),
        "uv",
        Float32(1.5),
        Float32(0.5),
        Float32(0.0),
        Float32(0.01),
        Vec3(0.5, 0.5, 0.5),
        Vec3(0.5, 0.5, 0.5),
        Vec3(0.3, 0.3, 0.3),
        0,
        "",
        "",
        "",
        "",
    )


def _empty_hero_material_data() -> HeroMaterialData:
    return HeroMaterialData(
        _empty_pbr_spec(),
        PeriodicPbrSet(1, 1),
        StageMaterial(),
        Vec3(0.5, 0.5, 0.5),
        Float32(0.5),
        Float32(0.0),
    )


def _hero_ascii_lower(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _hero_title_from_slug(slug: String) -> String:
    var b = slug.as_bytes()
    var out = List[UInt8](capacity=len(b))
    var cap_next = True
    for i in range(len(b)):
        var c = b[i]
        if c == 95 or c == 45 or c == 47:
            out.append(32)
            cap_next = True
        elif cap_next and c >= 97 and c <= 122:
            out.append(c - 32)
            cap_next = False
        else:
            out.append(c)
            cap_next = False
    return String(unsafe_from_utf8=out)


def _normalize_hero_category(category: String) -> String:
    var c = _hero_ascii_lower(String(category.strip()))
    if c == "" or c == "all":
        return "all"
    if c == "prop" or c == "props":
        return "prop"
    if c == "foliage":
        return "foliage"
    if c == "material" or c == "materials":
        return "material"
    return c


def _make_prop_entry(
    key: String,
    name: String,
    subcategory: String,
    tags: String,
    summary: String,
    preview_rgb: Vec3,
    roughness: Float32,
    metallic: Float32,
) -> HeroAssetEntry:
    var id = "prop/" + key
    return HeroAssetEntry(
        id,
        "cc0://" + id,
        name,
        "prop",
        subcategory,
        "CC0",
        tags,
        summary,
        key,
        preview_rgb,
        roughness,
        metallic,
    )


def _make_foliage_entry(
    key: String,
    name: String,
    subcategory: String,
    tags: String,
    summary: String,
    preview_rgb: Vec3,
    roughness: Float32,
) -> HeroAssetEntry:
    var id = "foliage/" + key
    return HeroAssetEntry(
        id,
        "cc0://" + id,
        name,
        "foliage",
        subcategory,
        "CC0",
        tags,
        summary,
        key,
        preview_rgb,
        roughness,
        Float32(0.0),
    )


def list_hero_library() -> List[HeroAssetEntry]:
    """Enumerates all curated built-in CC0 hero props, foliage, and calibrated PBR materials."""
    var out = List[HeroAssetEntry]()

    # ---- Props: Architecture & Street (`arch_kit`) ----
    out.append(_make_prop_entry(
        "colonnade_bay",
        "Colonnade Arcade Bay",
        "architecture",
        "arch colonnade stone bay arcade pillar civic",
        "Beveled classical stone arcade bay with twin piers and architrave (arch_kit).",
        Vec3(0.76, 0.73, 0.68),
        Float32(0.46),
        Float32(0.12),
    ))
    out.append(_make_prop_entry(
        "facade_mullion_grid",
        "Facade Mullion Grid",
        "architecture",
        "arch facade curtainwall mullion metal glass clearcoat",
        "Anodized architectural curtain-wall mullion and spandrel grid (arch_kit).",
        Vec3(0.32, 0.37, 0.44),
        Float32(0.32),
        Float32(0.78),
    ))
    out.append(_make_prop_entry(
        "rooftop_hvac_chiller",
        "Rooftop HVAC Chiller",
        "industrial",
        "hvac rooftop chiller industrial vent fan metal",
        "Multi-fan commercial rooftop HVAC chiller unit with louvres and piping (arch_kit).",
        Vec3(0.55, 0.58, 0.62),
        Float32(0.42),
        Float32(0.58),
    ))
    out.append(_make_prop_entry(
        "vtol_helipad",
        "VTOL Helipad Deck",
        "architecture",
        "helipad vtol rooftop landing beacon emissive",
        "Octagonal VTOL landing pad with perimeter deck and HDR emissive beacons (arch_kit).",
        Vec3(0.34, 0.37, 0.42),
        Float32(0.52),
        Float32(0.20),
    ))
    out.append(_make_prop_entry(
        "street_traffic_cantilever",
        "Traffic Signal Cantilever",
        "street",
        "street traffic signal cantilever mast emissive urban",
        "Urban cantilevered traffic signal mast with glowing LED signal lenses (arch_kit).",
        Vec3(0.26, 0.29, 0.34),
        Float32(0.34),
        Float32(0.78),
    ))
    out.append(_make_prop_entry(
        "street_bollard_grate",
        "Street Bollard & Tree Grate",
        "street",
        "street bollard grate steel emissive cyan urban",
        "Cast-metal urban bollard with slotted grate and cyan HDR beacon collar (arch_kit).",
        Vec3(0.30, 0.34, 0.39),
        Float32(0.30),
        Float32(0.82),
    ))
    out.append(_make_prop_entry(
        "transit_shelter",
        "Metro Transit Shelter",
        "street",
        "street transit bus shelter glass emissive lightbox urban",
        "Cantilevered urban transit shelter with bench and illuminated lightbox (arch_kit).",
        Vec3(0.38, 0.44, 0.50),
        Float32(0.32),
        Float32(0.72),
    ))
    out.append(_make_prop_entry(
        "cyber_billboard",
        "Cyber Neon Billboard",
        "street",
        "cyberpunk neon billboard sign emissive 512x512 urban",
        "Steel stanchion billboard frame with procedural 512x512 neon signage (arch_kit).",
        Vec3(0.18, 0.72, 0.92),
        Float32(0.28),
        Float32(0.75),
    ))

    # ---- Props: Catmull-Clark SubD Vehicles & Showcase Forms ----
    out.append(_make_prop_entry(
        "subd_supercar",
        "SubD Supercar Coupe",
        "vehicle",
        "subd supercar car vehicle clearcoat glass sports",
        "Sculpted widebody Catmull-Clark supercar with smoked glass canopy (subd_showcase).",
        Vec3(0.85, 0.11, 0.23),
        Float32(0.24),
        Float32(0.35),
    ))
    out.append(_make_prop_entry(
        "subd_spinner_hovercar",
        "SubD Spinner Hovercar",
        "vehicle",
        "subd spinner hovercar scifi vehicle canopy clearcoat",
        "Twin-prong mag-lev Spinner hovercar with clearcoat hull and canopy (subd_showcase).",
        Vec3(0.16, 0.21, 0.29),
        Float32(0.28),
        Float32(0.42),
    ))
    out.append(_make_prop_entry(
        "subd_coupe",
        "SubD Fastback Coupe",
        "vehicle",
        "subd coupe car traffic vehicle urban orange",
        "Watertight Catmull-Clark fastback coupe with glasshouse (subd_showcase).",
        Vec3(0.91, 0.35, 0.05),
        Float32(0.28),
        Float32(0.30),
    ))
    out.append(_make_prop_entry(
        "subd_cyber_sedan",
        "SubD Cyber Sedan",
        "vehicle",
        "subd sedan car traffic vehicle cyber slate",
        "Angular Catmull-Clark cyber sedan with separate glasshouse (subd_showcase).",
        Vec3(0.23, 0.28, 0.35),
        Float32(0.28),
        Float32(0.30),
    ))
    out.append(_make_prop_entry(
        "subd_armored_van",
        "SubD Armored Van",
        "vehicle",
        "subd van armored truck traffic vehicle heavy",
        "Heavy Catmull-Clark armored utility van with viewport glass (subd_showcase).",
        Vec3(0.17, 0.19, 0.23),
        Float32(0.32),
        Float32(0.38),
    ))
    out.append(_make_prop_entry(
        "subd_coaster_car",
        "SubD Coaster Car",
        "vehicle",
        "subd coaster train car ride theme park shell interior",
        "Contoured Catmull-Clark coaster train shell and cockpit bolster (subd_showcase).",
        Vec3(0.88, 0.19, 0.19),
        Float32(0.22),
        Float32(0.28),
    ))
    out.append(_make_prop_entry(
        "material_orb",
        "SubD Material Preview Orb",
        "subd",
        "subd material orb sphere shaderball lookdev preview",
        "Creased Catmull-Clark lookdev preview orb with pedestal crease (subd).",
        Vec3(0.84, 0.22, 0.18),
        Float32(0.16),
        Float32(0.75),
    ))
    out.append(_make_prop_entry(
        "catmull_torus",
        "SubD Catmull Torus",
        "subd",
        "subd torus ring geometry lookdev",
        "Semi-sharp creased 12x8 Catmull-Clark subdivision torus (subd).",
        Vec3(0.20, 0.64, 0.94),
        Float32(0.18),
        Float32(0.82),
    ))

    # ---- Props: Inline SDF Solid Modeling Recipes (`model_recipe` + `contour_sdf`) ----
    out.append(_make_prop_entry(
        "sdf_stone_lantern",
        "SDF Garden Stone Lantern",
        "sdf_sculpt",
        "sdf recipe stone lantern garden carved dual contouring",
        "Carved stone garden lantern meshed from inline SDF CSG recipe (model_recipe).",
        Vec3(0.62, 0.60, 0.56),
        Float32(0.72),
        Float32(0.0),
    ))
    out.append(_make_prop_entry(
        "sdf_pedestal_plinth",
        "SDF Carved Pedestal Plinth",
        "sdf_sculpt",
        "sdf recipe pedestal plinth column stand stone gallery",
        "Stepped architectural gallery plinth meshed via inline SDF CSG recipe (model_recipe).",
        Vec3(0.74, 0.72, 0.68),
        Float32(0.58),
        Float32(0.02),
    ))
    out.append(_make_prop_entry(
        "sdf_arch_monolith",
        "SDF Portal Arch Monolith",
        "sdf_sculpt",
        "sdf recipe arch portal monolith gate stone ruin",
        "Cutaway stone portal monolith meshed via inline SDF CSG recipe (model_recipe).",
        Vec3(0.48, 0.50, 0.54),
        Float32(0.66),
        Float32(0.05),
    ))

    # ---- Foliage: Trees, Understory, Space-Colonization Botany & Reference Fern ----
    out.append(_make_foliage_entry(
        "botanical_oak",
        "Botanical Oak Tree",
        "tree",
        "foliage tree oak broadleaf bark canopy cutout",
        "Fluted oak trunk + 72 curved leaf sprig cards with 512x512 oak atlas (foliage).",
        Vec3(0.26, 0.52, 0.22),
        Float32(0.56),
    ))
    out.append(_make_foliage_entry(
        "botanical_pine",
        "Botanical Pine Tree",
        "tree",
        "foliage tree pine conifer evergreen needle bark",
        "Whorled conifer trunk + 76 needle sprig cards with 512x512 pine atlas (foliage).",
        Vec3(0.18, 0.42, 0.22),
        Float32(0.60),
    ))
    out.append(_make_foliage_entry(
        "botanical_palm",
        "Botanical Tropical Palm",
        "tree",
        "foliage tree palm tropical frond coconut coastal",
        "Curved scarred palm trunk with coconuts and 14 arching V-folded fronds (foliage).",
        Vec3(0.32, 0.58, 0.24),
        Float32(0.50),
    ))
    out.append(_make_foliage_entry(
        "urban_ginkgo_tree",
        "Urban Golden Ginkgo",
        "tree",
        "foliage tree ginkgo urban autumn gold avenue",
        "Ascending urban ginkgo scaffold + golden-chartreuse sprig canopy (foliage).",
        Vec3(0.86, 0.72, 0.22),
        Float32(0.52),
    ))
    out.append(_make_foliage_entry(
        "grass_wildflower_tuft",
        "Grass & Wildflower Tuft",
        "groundcover",
        "foliage grass wildflower tuft meadow groundcover",
        "Curved 3D grass rosette with dual cupped wildflower blossoms (foliage).",
        Vec3(0.38, 0.64, 0.26),
        Float32(0.58),
    ))
    out.append(_make_foliage_entry(
        "manicured_hedge_planter",
        "Manicured Hedge Planter",
        "shrub",
        "foliage hedge planter boxwood plaza stone curb",
        "Chamfered granite planter curb + sculpted boxwood hedge with sprig cards (foliage).",
        Vec3(0.22, 0.50, 0.24),
        Float32(0.58),
    ))
    out.append(_make_foliage_entry(
        "flowering_bush",
        "Flowering Park Bush",
        "shrub",
        "foliage bush shrub flower blossom park",
        "Organic domed shrub combining leafy sprig rosettes and 3D blossoms (foliage).",
        Vec3(0.28, 0.56, 0.28),
        Float32(0.54),
    ))
    out.append(_make_foliage_entry(
        "botany_living_tree",
        "Botany Space-Colonization Tree",
        "botany",
        "foliage botany space colonization living tree branches canopy",
        "Phototropic space-colonization branching tree + anchored sprig canopy (botany).",
        Vec3(0.36, 0.44, 0.24),
        Float32(0.72),
    ))
    out.append(_make_foliage_entry(
        "botany_climbing_vines",
        "Botany Climbing Ivy Vines",
        "botany",
        "foliage botany climbing ivy vines wall overhang",
        "Surface-adhering climbing woody vines + sprig foliage anchors (botany).",
        Vec3(0.24, 0.48, 0.20),
        Float32(0.68),
    ))
    out.append(_make_foliage_entry(
        "reference_fern",
        "Radial Woodland Fern",
        "fern",
        "foliage fern frond woodland understory reference",
        "7-frond radial woodland fern synthesized from procedural frond silhouette (reference_fern).",
        Vec3(0.24, 0.55, 0.22),
        Float32(0.74),
    ))

    # ---- Materials: All 50 Calibrated Seamless PBR Materials (`pbr_atlas`) ----
    var specs = get_pbr_atlas()
    for i in range(len(specs)):
        ref sp = specs[i]
        var mid = "material/" + sp.id
        var tags = (
            sp.category
            + ", "
            + sp.projection
            + ", "
            + sp.best_objects
            + ", "
            + sp.recommended_weathering
            + ", "
            + sp.pairs_well_with
        )
        var summary = (
            "Seamless CC0 PBR ("
            + sp.projection
            + ", "
            + String(sp.real_world_size_m)
            + "m tile): "
            + sp.best_objects
        )
        out.append(HeroAssetEntry(
            mid,
            "cc0://" + mid,
            _hero_title_from_slug(sp.id),
            "material",
            sp.category,
            "CC0",
            tags,
            summary,
            sp.id,
            sp.color_a,
            sp.base_roughness,
            sp.base_metallic,
        ))

    return out^


def search_hero_library(category: String = "all", query: String = "") -> List[HeroAssetEntry]:
    """Filters the CC0 Hero Library by category (`all`/`prop`/`foliage`/`material`) and substring query."""
    var cat = _normalize_hero_category(category)
    var q = _hero_ascii_lower(String(query.strip()))
    var all_items = list_hero_library()
    var out = List[HeroAssetEntry]()
    for i in range(len(all_items)):
        ref it = all_items[i]
        if cat != "all" and it.category != cat:
            continue
        if q.byte_length() > 0:
            var hit = (
                _hero_ascii_lower(it.id).find(q).or_else(-1) >= 0
                or _hero_ascii_lower(it.name).find(q).or_else(-1) >= 0
                or _hero_ascii_lower(it.category).find(q).or_else(-1) >= 0
                or _hero_ascii_lower(it.subcategory).find(q).or_else(-1) >= 0
                or _hero_ascii_lower(it.tags).find(q).or_else(-1) >= 0
                or _hero_ascii_lower(it.summary).find(q).or_else(-1) >= 0
                or _hero_ascii_lower(it.builder_key).find(q).or_else(-1) >= 0
            )
            if not hit:
                continue
        out.append(it.copy())
    return out^


def find_hero_asset(id_or_uri: String) -> Tuple[Bool, HeroAssetEntry]:
    """Resolves a CC0 asset by `"cc0://..."` URI, `"category/key"` ID, or `"builder_key"`."""
    var raw = _hero_ascii_lower(String(id_or_uri.strip()))
    if raw.byte_length() == 0:
        return (False, _empty_hero_entry())
    var key = String(raw[byte=6:]) if raw.startswith("cc0://") else raw
    var all_items = list_hero_library()
    for i in range(len(all_items)):
        if _hero_ascii_lower(all_items[i].id) == key:
            return (True, all_items[i].copy())
    for i in range(len(all_items)):
        if _hero_ascii_lower(all_items[i].builder_key) == key:
            return (True, all_items[i].copy())
    return (False, _empty_hero_entry())


def _normalize_hero_key(id_or_key: String, expected_cat: String) -> String:
    var raw = _hero_ascii_lower(String(id_or_key.strip()))
    var step1 = String(raw[byte=6:]) if raw.startswith("cc0://") else raw
    var pref = expected_cat + "/"
    if step1.startswith(pref):
        return String(step1[byte=pref.byte_length():])
    return step1


def _make_part(
    name: String,
    var mesh: NativeMesh,
    tex_tag: String = "",
    var albedo_pixels: List[UInt32] = List[UInt32](),
    var normal_pixels: List[Vec3] = List[Vec3](),
    tex_width: Int = 0,
    tex_height: Int = 0,
) -> HeroMeshPart:
    mesh.ensure_bounds()
    return HeroMeshPart(
        name,
        mesh^,
        tex_tag,
        albedo_pixels^,
        normal_pixels^,
        tex_width,
        tex_height,
    )


def _build_subd_material_orb_mesh(radius: Float32 = 0.88, levels: Int = 3) -> NativeMesh:
    var cage = SubdCage()
    var s = radius * Float32(1.18)
    var v0 = cage.add_vert(Vec3(-s, -s * Float32(0.92), s))
    var v1 = cage.add_vert(Vec3(s, -s * Float32(0.92), s))
    var v2 = cage.add_vert(Vec3(s, s, s))
    var v3 = cage.add_vert(Vec3(-s, s, s))
    var v4 = cage.add_vert(Vec3(-s, -s * Float32(0.92), -s))
    var v5 = cage.add_vert(Vec3(s, -s * Float32(0.92), -s))
    var v6 = cage.add_vert(Vec3(s, s, -s))
    var v7 = cage.add_vert(Vec3(-s, s, -s))

    cage.add_quad(v0, v1, v2, v3)
    cage.add_quad(v5, v4, v7, v6)
    cage.add_quad(v1, v5, v6, v2)
    cage.add_quad(v4, v0, v3, v7)
    cage.add_quad(v3, v2, v6, v7)
    cage.add_quad(v4, v5, v1, v0)

    cage.set_edge_sharpness(v4, v5, Float32(2.2))
    cage.set_edge_sharpness(v5, v1, Float32(2.2))
    cage.set_edge_sharpness(v1, v0, Float32(2.2))
    cage.set_edge_sharpness(v0, v4, Float32(2.2))

    var parts = creased_subdivide(cage, levels=max(2, min(4, levels)), split_sharp_threshold=Float32(1.6))
    var m = parts[0].copy() if len(parts) > 0 else NativeMesh()
    m.base_color = UInt32(0xFFD6382E)
    m.roughness = Float32(0.16)
    m.metallic = Float32(0.75)
    m.clearcoat = Float32(0.88)
    m.clearcoat_roughness = Float32(0.05)
    m.ensure_bounds()
    return m^


def _build_subd_catmull_torus_mesh(
    major_r: Float32 = 0.82,
    minor_r: Float32 = 0.30,
    levels: Int = 2,
) -> NativeMesh:
    comptime NU: Int = 12
    comptime NV: Int = 8
    var cage = SubdCage()
    var two_pi = Float32(6.28318530718)
    for iu in range(NU):
        var u = Float32(iu) * two_pi / Float32(NU)
        var cu = cos(u)
        var su = sin(u)
        for iv in range(NV):
            var v = Float32(iv) * two_pi / Float32(NV)
            var rr = major_r + minor_r * cos(v)
            var yy = minor_r * sin(v)
            _ = cage.add_vert(Vec3(rr * cu, yy, rr * su))

    for iu in range(NU):
        var iu1 = (iu + 1) % NU
        for iv in range(NV):
            var iv1 = (iv + 1) % NV
            var a = iu * NV + iv
            var b = iu * NV + iv1
            var c = iu1 * NV + iv1
            var d = iu1 * NV + iv
            cage.add_quad(a, b, c, d)
            if iv == 0 or iv == (NV // 2):
                cage.set_edge_sharpness(a, d, Float32(1.35))

    var parts = creased_subdivide(cage, levels=max(1, min(3, levels)), split_sharp_threshold=Float32(1.8))
    var m = parts[0].copy() if len(parts) > 0 else NativeMesh()
    m.base_color = UInt32(0xFF33A3F0)
    m.roughness = Float32(0.18)
    m.metallic = Float32(0.82)
    m.ensure_bounds()
    return m^


def _build_cyber_billboard_parts(variant: Int) -> List[HeroMeshPart]:
    var parts = List[HeroMeshPart]()

    # 1. Steel frame & stanchion structure
    var mb_frame = MeshBuilder(base_color=0xFF2B313B, roughness=0.34, metallic=0.82)
    mb_frame.add_beveled_box(Vec3(-1.35, 1.85, 0.0), Vec3(0.10, 1.85, 0.10), bevel=0.02, color=0xFF343B46)
    mb_frame.add_beveled_box(Vec3(1.35, 1.85, 0.0), Vec3(0.10, 1.85, 0.10), bevel=0.02, color=0xFF343B46)
    mb_frame.add_beveled_box(Vec3(0.0, 2.55, 0.0), Vec3(1.52, 1.18, 0.14), bevel=0.03, color=0xFF1F242C)
    mb_frame.add_beveled_box(Vec3(0.0, 0.06, 0.0), Vec3(1.65, 0.06, 0.36), bevel=0.02, color=0xFF495057)
    var frame_m = mb_frame^.finish()
    parts.append(_make_part("frame", frame_m^))

    # 2. Glowing 512x512 cyber billboard display face
    var mb_disp = MeshBuilder(
        base_color=0xFFFFFFFF,
        roughness=0.18,
        metallic=0.05,
        emissive_color=Vec3(1.0, 1.0, 1.0),
        emissive_strength=2.2,
    )
    var zf = Float32(0.152)
    var x0 = Float32(-1.36)
    var x1 = Float32(1.36)
    var y0 = Float32(1.48)
    var y1 = Float32(3.62)
    var nf = Vec3(0.0, 0.0, 1.0)
    var v0 = mb_disp.add_vertex(Vec3(x0, y0, zf), nf, 0.0, 1.0)
    var v1 = mb_disp.add_vertex(Vec3(x1, y0, zf), nf, 1.0, 1.0)
    var v2 = mb_disp.add_vertex(Vec3(x1, y1, zf), nf, 1.0, 0.0)
    var v3 = mb_disp.add_vertex(Vec3(x0, y1, zf), nf, 0.0, 0.0)
    mb_disp.add_quad(v0, v1, v2, v3)

    var zb = Float32(-0.152)
    var nb = Vec3(0.0, 0.0, -1.0)
    var b0 = mb_disp.add_vertex(Vec3(x1, y0, zb), nb, 0.0, 1.0)
    var b1 = mb_disp.add_vertex(Vec3(x0, y0, zb), nb, 1.0, 1.0)
    var b2 = mb_disp.add_vertex(Vec3(x0, y1, zb), nb, 1.0, 0.0)
    var b3 = mb_disp.add_vertex(Vec3(x1, y1, zb), nb, 0.0, 0.0)
    mb_disp.add_quad(b0, b1, b2, b3)

    var disp_m = mb_disp^.finish()
    var v_id = variant & 7
    var px = bake_cyber_billboard_512(v_id)
    parts.append(_make_part(
        "screen",
        disp_m^,
        tex_tag="billboard_" + String(v_id),
        albedo_pixels=px^,
        tex_width=512,
        tex_height=512,
    ))
    return parts^


def _sdf_recipe_source(key: String) raises -> Tuple[String, UInt32, Float32, Float32]:
    if key == "sdf_stone_lantern":
        var src = """
# Garden Stone Lantern (inline SDF CSG recipe)
box 0.80 0.16 0.80 at 0.0 0.08 0.0
add cylinder 0.14 0.90 at 0.0 0.60 0.0
add round_box 0.62 0.44 0.62 0.05 at 0.0 1.24 0.0
cut box 0.28 0.26 0.72 at 0.0 1.24 0.0
cut box 0.72 0.26 0.28 at 0.0 1.24 0.0
add round_box 0.92 0.16 0.92 0.04 at 0.0 1.54 0.0
add sphere 0.16 at 0.0 1.72 0.0
"""
        return (src, UInt32(0xFF9E9A90), Float32(0.72), Float32(0.0))
    if key == "sdf_pedestal_plinth":
        var src = """
# Carved Gallery Pedestal Plinth
round_box 1.20 0.18 1.20 0.03 at 0.0 0.09 0.0
add cylinder 0.38 0.96 at 0.0 0.66 0.0
add round_box 1.04 0.16 1.04 0.03 at 0.0 1.20 0.0
cut torus 0.44 0.07 at 0.0 0.66 0.0
"""
        return (src, UInt32(0xFFBDB8AF), Float32(0.58), Float32(0.02))
    if key == "sdf_arch_monolith":
        var src = """
# Cutaway Portal Arch Monolith
round_box 2.20 2.60 0.68 0.08 at 0.0 1.30 0.0
cut box 1.10 1.55 0.90 at 0.0 0.78 0.0
cut cylinder 0.55 0.90 at 0.0 1.55 0.0
"""
        return (src, UInt32(0xFF7A7E86), Float32(0.66), Float32(0.05))
    raise Error("Unknown SDF recipe prop key: " + key)


def _finalize_sdf_mesh(mut mesh: NativeMesh, base_color: UInt32, roughness: Float32, metallic: Float32):
    mesh.base_color = base_color
    mesh.roughness = roughness
    mesh.metallic = metallic
    var vc = mesh.vertex_count()
    if len(mesh.texcoords) < vc * 2:
        mesh.texcoords.clear()
        for i in range(vc):
            var px = mesh.positions[i * 3 + 0]
            var py = mesh.positions[i * 3 + 1]
            var pz = mesh.positions[i * 3 + 2]
            mesh.texcoords.append((px + pz) * Float32(0.5))
            mesh.texcoords.append(py * Float32(0.5))
    if len(mesh.colors) < vc * 4:
        mesh.colors.clear()
        var r = UInt8((base_color >> 16) & 255)
        var g = UInt8((base_color >> 8) & 255)
        var b = UInt8(base_color & 255)
        for _ in range(vc):
            mesh.colors.append(r)
            mesh.colors.append(g)
            mesh.colors.append(b)
            mesh.colors.append(UInt8(255))
    if len(mesh.ao) < vc:
        mesh.ao.clear()
        for _ in range(vc):
            mesh.ao.append(UInt8(230))
    mesh.ensure_bounds()


def _build_anchor_sprig_canopy(botany_out: BotanyMeshOutput, sprig_scale: Float32 = 1.0) -> NativeMesh:
    """Builds a cross-foil leaf sprig mesh from `BotanyMeshOutput.anchors`."""
    var mb = MeshBuilder(
        base_color=0xFFFFFFFF,
        roughness=0.56,
        metallic=0.0,
        alpha_mode=1,
        double_sided=True,
    )
    var n_anchors = min(len(botany_out.anchors), 96)
    var step = max(1, len(botany_out.anchors) // max(1, n_anchors))
    var idx = 0
    while idx < len(botany_out.anchors):
        ref a = botany_out.anchors[idx]
        var dir = a.normal.normalized()
        if dir.length_squared() < Float32(0.01):
            dir = Vec3(0.0, 1.0, 0.0)
        var up_ref = Vec3(0.0, 1.0, 0.0) if abs(dir.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
        var right = dir.cross(up_ref).normalized()
        var up = right.cross(dir).normalized()
        var sz = max(Float32(0.22), a.scale * Float32(0.85)) * sprig_scale
        var hw = sz * Float32(0.55)
        var col = UInt32(0xFF9AC87C) if a.branch_level >= 2 else UInt32(0xFF74A85C)

        # Card A
        var p0 = a.pos - right * hw
        var p1 = a.pos + right * hw
        var p2 = a.pos + dir * sz + right * hw
        var p3 = a.pos + dir * sz - right * hw
        var v0 = mb.add_vertex(p0, up, 0.0, 0.0, color=col, ao=UInt8(175))
        var v1 = mb.add_vertex(p1, up, 1.0, 0.0, color=col, ao=UInt8(175))
        var v2 = mb.add_vertex(p2, up, 1.0, 1.0, color=col, ao=UInt8(245))
        var v3 = mb.add_vertex(p3, up, 0.0, 1.0, color=col, ao=UInt8(245))
        mb.add_quad(v0, v1, v2, v3)

        # Orthogonal cross Card B
        var q0 = a.pos - up * hw
        var q1 = a.pos + up * hw
        var q2 = a.pos + dir * sz + up * hw
        var q3 = a.pos + dir * sz - up * hw
        var u0 = mb.add_vertex(q0, right, 0.0, 0.0, color=col, ao=UInt8(175))
        var u1 = mb.add_vertex(q1, right, 1.0, 0.0, color=col, ao=UInt8(175))
        var u2 = mb.add_vertex(q2, right, 1.0, 1.0, color=col, ao=UInt8(245))
        var u3 = mb.add_vertex(q3, right, 0.0, 1.0, color=col, ao=UInt8(245))
        mb.add_quad(u0, u1, u2, u3)

        idx += step

    var mesh = mb^.finish()
    mesh.ensure_bounds()
    return mesh^


def _synthesize_procedural_fern_image() -> NativeImage:
    """Synthesizes a 32x64 upright lanceolate frond silhouette (`NativeImage`) for `FernReference`."""
    var w = 32
    var h = 64
    var img = NativeImage()
    img.valid = True
    img.width = w
    img.height = h
    img.bit_depth = 8
    img.pixels = List[UInt32](length=w * h, fill=UInt32(0x00000000))
    var cx = Float32(w - 1) * Float32(0.5)
    for y in range(4, h - 4):
        var t = Float32(y - 4) / Float32(h - 9)  # 0 at tip, 1 at stem base
        var env = sin(Float32(0.14) + (Float32(1.0) - t) * Float32(2.86))
        var half_w = max(Float32(1.5), Float32(11.0) * max(Float32(0.15), env))
        for x in range(w):
            var dx = abs(Float32(x) - cx)
            if dx <= half_w:
                var g = Int(Float32(118.0) + (Float32(1.0) - t) * Float32(52.0))
                var r = Int(Float32(44.0) + (Float32(1.0) - t) * Float32(24.0))
                var b = Int(Float32(36.0) + (Float32(1.0) - t) * Float32(14.0))
                img.pixels[y * w + x] = (
                    UInt32(0xFF000000)
                    | (UInt32(r) << UInt32(16))
                    | (UInt32(g) << UInt32(8))
                    | UInt32(b)
                )
    return img^


def instantiate_hero_prop(id_or_key: String, seed: Int = 7) raises -> List[HeroMeshPart]:
    """Generates procedural `NativeMesh` parts (and optional textures) for any CC0 hero prop."""
    var key = _normalize_hero_key(id_or_key, "prop")
    var parts = List[HeroMeshPart]()

    if key == "colonnade_bay":
        parts.append(_make_part("colonnade_bay", build_colonnade_arcade_bay()))
        return parts^
    if key == "facade_mullion_grid":
        parts.append(_make_part("facade_mullion_grid", build_facade_mullion_spandrel_grid()))
        return parts^
    if key == "rooftop_hvac_chiller":
        parts.append(_make_part("rooftop_hvac_chiller", build_rooftop_hvac_chiller()))
        return parts^
    if key == "vtol_helipad":
        var p = build_rooftop_vtol_helipad_parts()
        parts.append(_make_part("deck", p[0].copy()))
        parts.append(_make_part("hdr_beacons", p[1].copy()))
        return parts^
    if key == "street_traffic_cantilever":
        var p = build_street_traffic_cantilever_parts()
        parts.append(_make_part("mast_housings", p[0].copy()))
        parts.append(_make_part("hdr_lenses", p[1].copy()))
        return parts^
    if key == "street_bollard_grate":
        var p = build_street_bollard_and_grate_parts()
        parts.append(_make_part("bollard_grate", p[0].copy()))
        parts.append(_make_part("hdr_collar", p[1].copy()))
        return parts^
    if key == "transit_shelter":
        var p = build_transit_shelter_parts()
        parts.append(_make_part("shelter_structure", p[0].copy()))
        parts.append(_make_part("hdr_lightbox", p[1].copy()))
        return parts^
    if key == "cyber_billboard":
        return _build_cyber_billboard_parts(seed)

    if key == "subd_supercar":
        var p = build_subd_supercar_body_and_glass()
        parts.append(_make_part("body", p[0].copy()))
        parts.append(_make_part("glass", p[1].copy()))
        return parts^
    if key == "subd_spinner_hovercar":
        var p = build_subd_spinner_hovercar_body_and_canopy()
        parts.append(_make_part("hull", p[0].copy()))
        parts.append(_make_part("canopy", p[1].copy()))
        return parts^
    if key == "subd_coupe":
        var p = build_subd_traffic_vehicle_parts(0)
        parts.append(_make_part("body", p[0].copy()))
        parts.append(_make_part("glass", p[1].copy()))
        return parts^
    if key == "subd_cyber_sedan":
        var p = build_subd_traffic_vehicle_parts(1)
        parts.append(_make_part("body", p[0].copy()))
        parts.append(_make_part("glass", p[1].copy()))
        return parts^
    if key == "subd_armored_van":
        var p = build_subd_traffic_vehicle_parts(2)
        parts.append(_make_part("body", p[0].copy()))
        parts.append(_make_part("glass", p[1].copy()))
        return parts^
    if key == "subd_coaster_car":
        var p = build_subd_coaster_car_parts(abs(seed) % 4)
        parts.append(_make_part("shell", p[0].copy()))
        parts.append(_make_part("interior", p[1].copy()))
        return parts^
    if key == "material_orb":
        parts.append(_make_part("material_orb", _build_subd_material_orb_mesh(Float32(0.88), 3)))
        return parts^
    if key == "catmull_torus":
        parts.append(_make_part("catmull_torus", _build_subd_catmull_torus_mesh(Float32(0.82), Float32(0.30), 2)))
        return parts^

    if key == "sdf_stone_lantern" or key == "sdf_pedestal_plinth" or key == "sdf_arch_monolith":
        var spec = _sdf_recipe_source(key)
        var recipe = parse_model_recipe(spec[0])
        var cfg = recipe.config(20)
        var sdf_mesh = contour_sdf(recipe.graph, cfg)
        _finalize_sdf_mesh(sdf_mesh, spec[1], spec[2], spec[3])
        parts.append(_make_part(key, sdf_mesh^))
        return parts^

    raise Error("Unknown CC0 hero prop: " + id_or_key)


def instantiate_hero_foliage(id_or_key: String, seed: Int = 7) raises -> List[HeroMeshPart]:
    """Generates procedural `NativeMesh` parts and botanical textures for any CC0 foliage entry."""
    var key = _normalize_hero_key(id_or_key, "foliage")
    var safe_seed = max(1, seed)
    var parts = List[HeroMeshPart]()

    if key == "botanical_oak":
        var t = build_botanical_oak(safe_seed, Float32(6.0))
        var bark = bake_fissured_bark_256()
        var sprig = bake_oak_leaf_sprig_512()
        parts.append(_make_part("trunk", t[0].copy(), "bark", bark[0].copy(), bark[1].copy(), 256, 256))
        parts.append(_make_part("canopy", t[1].copy(), "oak_sprig", sprig[0].copy(), sprig[1].copy(), 512, 512))
        return parts^

    if key == "botanical_pine":
        var t = build_botanical_pine(safe_seed, Float32(5.5))
        var bark = bake_fissured_bark_256()
        var sprig = bake_conifer_needle_sprig_512()
        parts.append(_make_part("trunk", t[0].copy(), "bark", bark[0].copy(), bark[1].copy(), 256, 256))
        parts.append(_make_part("canopy", t[1].copy(), "pine_sprig", sprig[0].copy(), sprig[1].copy(), 512, 512))
        return parts^

    if key == "botanical_palm":
        var t = build_botanical_palm(safe_seed, Float32(5.8))
        var bark = bake_fissured_bark_256()
        var frond = bake_palm_frond_512()
        parts.append(_make_part("trunk", t[0].copy(), "bark", bark[0].copy(), bark[1].copy(), 256, 256))
        parts.append(_make_part("canopy", t[1].copy(), "palm_frond", frond[0].copy(), frond[1].copy(), 512, 512))
        return parts^

    if key == "urban_ginkgo_tree":
        var t = build_urban_ginkgo_tree(safe_seed, Float32(5.2))
        var bark = bake_fissured_bark_256()
        var sprig = bake_oak_leaf_sprig_512()
        parts.append(_make_part("trunk", t[0].copy(), "bark", bark[0].copy(), bark[1].copy(), 256, 256))
        parts.append(_make_part("canopy", t[1].copy(), "oak_sprig", sprig[0].copy(), sprig[1].copy(), 512, 512))
        return parts^

    if key == "grass_wildflower_tuft":
        parts.append(_make_part("tuft", build_grass_wildflower_tuft(safe_seed)))
        return parts^

    if key == "manicured_hedge_planter":
        var p = build_manicured_hedge_and_planter()
        parts.append(_make_part("curb", p[0].copy()))
        parts.append(_make_part("hedge", p[1].copy()))
        return parts^

    if key == "flowering_bush":
        parts.append(_make_part("bush", build_flowering_bush(safe_seed, Float32(0.85))))
        return parts^

    if key == "botany_living_tree":
        var cfg = BotanyTreeConfig(overgrowth_years=Float32(65.0), seed=UInt32(safe_seed))
        var out = generate_living_tree(cfg)
        out.mesh.base_color = UInt32(0xFF7D5C3E)
        out.mesh.roughness = Float32(0.82)
        out.mesh.ensure_bounds()
        var bark = bake_fissured_bark_256()
        var sprig = bake_oak_leaf_sprig_512()
        parts.append(_make_part("branches", out.mesh.copy(), "bark", bark[0].copy(), bark[1].copy(), 256, 256))
        if len(out.anchors) > 0:
            var canopy = _build_anchor_sprig_canopy(out, Float32(1.0))
            if canopy.vertex_count() > 0:
                parts.append(_make_part("canopy", canopy^, "oak_sprig", sprig[0].copy(), sprig[1].copy(), 512, 512))
        return parts^

    if key == "botany_climbing_vines":
        var surf = SdfGraph()
        _ = surf.cylinder(Float32(0.55), Float32(2.2), Vec3(0.0, 2.2, 0.0))
        var starts = List[Vec3]()
        starts.append(Vec3(Float32(0.58), Float32(0.15), Float32(0.0)))
        starts.append(Vec3(Float32(-0.58), Float32(0.15), Float32(0.15)))
        starts.append(Vec3(Float32(0.0), Float32(0.15), Float32(0.58)))
        var out = generate_climbing_vines(starts, surf, overgrowth_years=Float32(60.0), seed=UInt32(safe_seed))
        out.mesh.base_color = UInt32(0xFF4F5D32)
        out.mesh.roughness = Float32(0.76)
        out.mesh.ensure_bounds()
        var bark = bake_fissured_bark_256()
        var sprig = bake_oak_leaf_sprig_512()
        parts.append(_make_part("vines", out.mesh.copy(), "bark", bark[0].copy(), bark[1].copy(), 256, 256))
        if len(out.anchors) > 0:
            var leaves = _build_anchor_sprig_canopy(out, Float32(0.65))
            if leaves.vertex_count() > 0:
                parts.append(_make_part("leaves", leaves^, "oak_sprig", sprig[0].copy(), sprig[1].copy(), 512, 512))
        return parts^

    if key == "reference_fern":
        var img = _synthesize_procedural_fern_image()
        var fern_ref = FernReference(img)
        var fern_mesh = build_reference_fern(fern_ref, lod=0, seed=safe_seed)
        fern_mesh.ensure_bounds()
        parts.append(_make_part(
            "fern",
            fern_mesh^,
            tex_tag="reference_fern",
            albedo_pixels=fern_ref.atlas.pixels.copy(),
            tex_width=fern_ref.atlas.width,
            tex_height=fern_ref.atlas.height,
        ))
        return parts^

    raise Error("Unknown CC0 hero foliage: " + id_or_key)


def instantiate_hero_material(
    id_or_key: String,
    resolution: Int = 128,
    seed: UInt32 = 101,
) -> HeroMaterialData:
    """Synthesizes seamless albedo/normal/ORM PBR maps and `StageMaterial` for a CC0 material."""
    var key = _normalize_hero_key(id_or_key, "material")
    var specs = get_pbr_atlas()
    var matched_idx = -1
    for i in range(len(specs)):
        if _hero_ascii_lower(specs[i].id) == key:
            matched_idx = i
            break
    var sp = specs[matched_idx].copy() if matched_idx >= 0 else specs[0].copy()
    var res = max(16, min(1024, resolution))
    var pbr = synthesize_atlas_material(sp.id, resolution=res, seed=seed)
    var sm = make_stage_material_from_pbr(
        pbr,
        tint=Vec3(1.0, 1.0, 1.0),
        roughness_scale=Float32(1.0),
        metallic_scale=Float32(1.0),
    )
    return HeroMaterialData(
        sp.copy(),
        pbr^,
        sm^,
        sp.color_a,
        sp.base_roughness,
        sp.base_metallic,
    )


def instantiate_hero_asset(
    id_or_uri: String,
    seed: Int = 7,
    resolution: Int = 128,
) raises -> HeroInstantiationResult:
    """Unified procedural instantiator for any CC0 hero prop, foliage, or PBR material entry."""
    var found = find_hero_asset(id_or_uri)
    if not found[0]:
        return HeroInstantiationResult(
            False,
            _empty_hero_entry(),
            List[HeroMeshPart](),
            _empty_hero_material_data(),
        )
    var entry = found[1].copy()
    if entry.category == "prop":
        var parts = instantiate_hero_prop(entry.builder_key, seed=seed)
        return HeroInstantiationResult(True, entry^, parts^, _empty_hero_material_data())
    if entry.category == "foliage":
        var parts = instantiate_hero_foliage(entry.builder_key, seed=seed)
        return HeroInstantiationResult(True, entry^, parts^, _empty_hero_material_data())
    var mat = instantiate_hero_material(entry.builder_key, resolution=resolution)
    return HeroInstantiationResult(True, entry^, List[HeroMeshPart](), mat^)
