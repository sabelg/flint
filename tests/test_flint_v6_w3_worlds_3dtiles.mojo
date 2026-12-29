"""Flint v6 Wave 3 — Initiative #10A Verification Suite (`tests/test_flint_v6_w3_worlds_3dtiles.mojo`).

Verifies all 5 pillars of Kilometer-Scale Worlds & OGC 3D Tiles 1.1 Streaming:
  1. Non-Destructive Per-Node-Payload `WorldRecipeGraph` + Subtractive `BrushLevel` CSG,
     Quake/TrenchBroom `.map` Import & Studio `BrushToolState` Audit Overlay (#81)
  2. Halo-Tiled `128x128` CDLOD `PagedTerrainAtlas`, Geological `StrataColumn` &
     Seamless Cross-Border Hydraulic/Fluvial Erosion (#77)
  3. Competitive Multi-Decade Forest Succession -> `BiomeScatterGraph` ->
     8-Biome `BotanySpeciesProfile` & Curved Sprig Foliage Pipeline (#79)
  4. Generative Door-Carved `FloorplanSpec`, 4-Sided `ScopeBox` CGA Facades,
     Ear-Clipped Concave Urban Roofs & Uncapped (>64-tile) Trail-Backtracking `WfcGrid3D` (#78)
  5. 6-Plane Frustum-Culled OGC 3D Tiles 1.1 (`.subtree`/`.cmpt`/`.i3dm`/`.pnts`),
     `_BATCHID`/`EXT_structural_metadata` Retention & Frame-Budgeted Async `JobPool`
     `AsyncTileStreamer` in `Stage3D` (#67)
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.city_gis import (
    CityBuilding,
    CityDataset,
    Frustum6,
    SUBTREE_SCHEME_QUADTREE,
    TILESET_BV_BOX,
    TILESET_BV_SPHERE,
    TILESET_REFINE_REPLACE,
    TileBatchMetadata,
    TilesetNode,
    TilesetSelection,
    TilesetTree,
    is_tile_in_frustum,
    morton_2d,
    parse_3dtiles_subtree,
    parse_b3dm_with_metadata,
    parse_cmpt_payload,
    parse_i3dm_payload,
    parse_pnts_payload,
    plan_3dtiles_http_requests,
    select_3dtiles_sse_culled,
    select_3dtiles_sse_report_culled,
)
from flint.core.math import Quat, Vec2, Vec3
from flint.platform.os import make_dirs, remove_file, write_file_durable
from flint.procedural.biome_scatter import BiomeExclusionZone, BiomeScatterGraph
from flint.procedural.botany import species_profile_for_biome_role
from flint.procedural.brush_level import (
    BrushLevel,
    audit_brush_sightline_and_clearance,
    brush_subtract,
    import_quake_map_brushes,
)
from flint.procedural.floorplan import (
    floorplan_to_3d_mesh,
    generate_floorplan_for_footprint,
    validate_floorplan,
)
from flint.procedural.fluvial_erosion import ErosionConfig, simulate_fluvial_erosion
from flint.procedural.foliage import build_species_foliage_tree
from flint.procedural.forest_succession import (
    ROLE_CLIMAX,
    ROLE_PIONEER,
    ROLE_RIPARIAN,
    ROLE_UNDERSTORY,
    biome_preset_names,
    simulate_forest_succession,
)
from flint.procedural.geology import StrataColumn
from flint.procedural.grammar_wfc import (
    BuildingStyle,
    SOCK_AIR,
    SOCK_GROUND,
    SOCK_PLAZA,
    SOCK_STREET,
    ScopeBox,
    WFC_ROLE_HOUSE,
    WFC_ROLE_PLAZA,
    WfcGrid3D,
    WfcTileDef,
    WfcTileSet,
    eval_cga_building_facades,
)
from flint.procedural.layout_solver import LayoutConstraint, LayoutEntityProxy
from flint.procedural.terrain_graph import PagedTerrainAtlas
from flint.procedural.urban_twilight import build_cga_urban_block, extrude_city_buildings_mesh
from flint.procedural.world_recipe import WorldRecipeGraph
from flint.render.city_web_export import export_3dtiles_metadata_json
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.render.virtual_mesh_stream import AsyncTileStreamer
from flint.sketch.stage import Stage3D
from flint.studio.brush_tool import BRUSH_MODE_CSG, BrushToolState


# ---------------------------------------------------------------------------
# Binary Test Builders for OGC 3D Tiles 1.1 Fixtures
# ---------------------------------------------------------------------------


def _append_u32_le(mut buf: List[UInt8], v: Int):
    var u = UInt32(v)
    buf.append(UInt8(u & UInt32(0xFF)))
    buf.append(UInt8((u >> UInt32(8)) & UInt32(0xFF)))
    buf.append(UInt8((u >> UInt32(16)) & UInt32(0xFF)))
    buf.append(UInt8((u >> UInt32(24)) & UInt32(0xFF)))


def _append_u64_le(mut buf: List[UInt8], v: Int):
    _append_u32_le(buf, v & 0xFFFFFFFF)
    _append_u32_le(buf, (v >> 32) & 0xFFFFFFFF)


def _append_u16_le(mut buf: List[UInt8], v: Int):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


def _append_f32_le(mut buf: List[UInt8], v: Float32):
    var bits = bitcast[DType.uint32](v)
    _append_u32_le(buf, Int(bits))


def _append_str_bytes(mut buf: List[UInt8], s: String):
    for b in s.as_bytes():
        buf.append(b)


def _pad_bytes(mut buf: List[UInt8], align: Int, pad_byte: UInt8):
    while len(buf) % align != 0:
        buf.append(pad_byte)


def _make_minimal_glb_with_batchid(cx: Float32, cy: Float32, cz: Float32, batch_id: Int) -> List[UInt8]:
    """Synthesizes a valid minimal GLB 2.0 triangle mesh carrying POSITION + _BATCHID."""
    var bin = List[UInt8]()
    # 3 vertices x 3 floats (36 bytes)
    _append_f32_le(bin, cx - Float32(4.0)); _append_f32_le(bin, cy); _append_f32_le(bin, cz - Float32(4.0))
    _append_f32_le(bin, cx + Float32(4.0)); _append_f32_le(bin, cy); _append_f32_le(bin, cz - Float32(4.0))
    _append_f32_le(bin, cx); _append_f32_le(bin, cy + Float32(8.0)); _append_f32_le(bin, cz + Float32(4.0))
    # 3 indices x u16 (6 bytes) + 2 bytes pad -> offset 36, len 6, next aligned 44
    _append_u16_le(bin, 0); _append_u16_le(bin, 1); _append_u16_le(bin, 2)
    _pad_bytes(bin, 4, UInt8(0))
    var bid_off = len(bin)  # 44
    # 3 _BATCHID values x u16 (6 bytes) -> padded to 4
    _append_u16_le(bin, batch_id)
    _append_u16_le(bin, batch_id)
    _append_u16_le(bin, batch_id)
    _pad_bytes(bin, 4, UInt8(0))

    var jstr = (
        '{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],'
        + '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"_BATCHID":2},"indices":1}]}],'
        + '"buffers":[{"byteLength":' + String(len(bin)) + '}],'
        + '"bufferViews":['
        + '{"buffer":0,"byteOffset":0,"byteLength":36},'
        + '{"buffer":0,"byteOffset":36,"byteLength":6},'
        + '{"buffer":0,"byteOffset":' + String(bid_off) + ',"byteLength":6}],'
        + '"accessors":['
        + '{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-10,-10,-10],"max":[10,20,10]},'
        + '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"},'
        + '{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}]}'
    )
    var jbytes = List[UInt8]()
    _append_str_bytes(jbytes, jstr)
    _pad_bytes(jbytes, 4, UInt8(32))

    var total = 12 + 8 + len(jbytes) + 8 + len(bin)
    var out = List[UInt8](capacity=total)
    _append_str_bytes(out, "glTF")
    _append_u32_le(out, 2)
    _append_u32_le(out, total)
    _append_u32_le(out, len(jbytes))
    _append_u32_le(out, 0x4E4F534A)
    for i in range(len(jbytes)):
        out.append(jbytes[i])
    _append_u32_le(out, len(bin))
    _append_u32_le(out, 0x004E4942)
    for i in range(len(bin)):
        out.append(bin[i])
    return out^


def _wrap_b3dm(glb: List[UInt8], ft_json: String, bt_json: String) -> List[UInt8]:
    var ft = List[UInt8]()
    _append_str_bytes(ft, ft_json)
    while (28 + len(ft)) % 8 != 0:
        ft.append(UInt8(32))
    var bt = List[UInt8]()
    _append_str_bytes(bt, bt_json)
    while len(bt) % 8 != 0:
        bt.append(UInt8(32))
    var total = 28 + len(ft) + len(bt) + len(glb)
    var out = List[UInt8](capacity=total)
    _append_str_bytes(out, "b3dm")
    _append_u32_le(out, 1)
    _append_u32_le(out, total)
    _append_u32_le(out, len(ft))
    _append_u32_le(out, 0)
    _append_u32_le(out, len(bt))
    _append_u32_le(out, 0)
    for i in range(len(ft)):
        out.append(ft[i])
    for i in range(len(bt)):
        out.append(bt[i])
    for i in range(len(glb)):
        out.append(glb[i])
    return out^


def _make_pnts_fixture() -> List[UInt8]:
    var ft_json = String('{"POINTS_LENGTH":3,"POSITION":{"byteOffset":0},"RGB":{"byteOffset":36},"BATCH_ID":{"byteOffset":48}}')
    var ft_j = List[UInt8]()
    _append_str_bytes(ft_j, ft_json)
    while (28 + len(ft_j)) % 8 != 0:
        ft_j.append(UInt8(32))
    var ft_bin = List[UInt8]()
    _append_f32_le(ft_bin, 1.0); _append_f32_le(ft_bin, 2.0); _append_f32_le(ft_bin, 3.0)
    _append_f32_le(ft_bin, 4.0); _append_f32_le(ft_bin, 5.0); _append_f32_le(ft_bin, 6.0)
    _append_f32_le(ft_bin, 7.0); _append_f32_le(ft_bin, 8.0); _append_f32_le(ft_bin, 9.0)
    # RGB (9 bytes + 3 pad = 12 bytes at offset 36..48)
    ft_bin.append(UInt8(255)); ft_bin.append(UInt8(0)); ft_bin.append(UInt8(0))
    ft_bin.append(UInt8(0)); ft_bin.append(UInt8(255)); ft_bin.append(UInt8(0))
    ft_bin.append(UInt8(0)); ft_bin.append(UInt8(0)); ft_bin.append(UInt8(255))
    ft_bin.append(UInt8(0)); ft_bin.append(UInt8(0)); ft_bin.append(UInt8(0))
    # BATCH_ID u16 x 3 at offset 48
    _append_u16_le(ft_bin, 0); _append_u16_le(ft_bin, 1); _append_u16_le(ft_bin, 2)
    _pad_bytes(ft_bin, 8, UInt8(0))

    var bt_j = List[UInt8]()
    _append_str_bytes(bt_j, '{"class":["roof","facade","street"]}')
    _pad_bytes(bt_j, 8, UInt8(32))

    var total = 28 + len(ft_j) + len(ft_bin) + len(bt_j)
    var out = List[UInt8](capacity=total)
    _append_str_bytes(out, "pnts")
    _append_u32_le(out, 1)
    _append_u32_le(out, total)
    _append_u32_le(out, len(ft_j))
    _append_u32_le(out, len(ft_bin))
    _append_u32_le(out, len(bt_j))
    _append_u32_le(out, 0)
    for i in range(len(ft_j)):
        out.append(ft_j[i])
    for i in range(len(ft_bin)):
        out.append(ft_bin[i])
    for i in range(len(bt_j)):
        out.append(bt_j[i])
    return out^


def _make_i3dm_fixture(glb: List[UInt8]) -> List[UInt8]:
    var ft_j = List[UInt8]()
    _append_str_bytes(ft_j, '{"INSTANCES_LENGTH":2,"POSITION":{"byteOffset":0},"SCALE":{"byteOffset":24}}')
    while (32 + len(ft_j)) % 8 != 0:
        ft_j.append(UInt8(32))
    var ft_bin = List[UInt8]()
    _append_f32_le(ft_bin, 10.0); _append_f32_le(ft_bin, 0.0); _append_f32_le(ft_bin, 20.0)
    _append_f32_le(ft_bin, -5.0); _append_f32_le(ft_bin, 1.0); _append_f32_le(ft_bin, 15.0)
    _append_f32_le(ft_bin, 1.5); _append_f32_le(ft_bin, 2.0)
    _pad_bytes(ft_bin, 8, UInt8(0))
    var bt_j = List[UInt8]()
    _append_str_bytes(bt_j, '{"tree_id":["oak_01","pine_02"]}')
    _pad_bytes(bt_j, 8, UInt8(32))

    var total = 32 + len(ft_j) + len(ft_bin) + len(bt_j) + len(glb)
    var out = List[UInt8](capacity=total)
    _append_str_bytes(out, "i3dm")
    _append_u32_le(out, 1)
    _append_u32_le(out, total)
    _append_u32_le(out, len(ft_j))
    _append_u32_le(out, len(ft_bin))
    _append_u32_le(out, len(bt_j))
    _append_u32_le(out, 0)
    _append_u32_le(out, 1)  # gltfFormat = 1 (embedded GLB)
    for i in range(len(ft_j)):
        out.append(ft_j[i])
    for i in range(len(ft_bin)):
        out.append(ft_bin[i])
    for i in range(len(bt_j)):
        out.append(bt_j[i])
    for i in range(len(glb)):
        out.append(glb[i])
    return out^


def _make_cmpt_fixture(tile_a: List[UInt8], tile_b: List[UInt8]) -> List[UInt8]:
    var total = 16 + len(tile_a) + len(tile_b)
    var out = List[UInt8](capacity=total)
    _append_str_bytes(out, "cmpt")
    _append_u32_le(out, 1)
    _append_u32_le(out, total)
    _append_u32_le(out, 2)
    for i in range(len(tile_a)):
        out.append(tile_a[i])
    for i in range(len(tile_b)):
        out.append(tile_b[i])
    return out^


def _make_binary_subtree_fixture() -> List[UInt8]:
    """Synthesizes an OGC 3D Tiles 1.1 binary `subt` `.subtree` for a 2-level quadtree (1 + 4 = 5 nodes)."""
    # Bitstream: level 0 root (bit 0 = 1), level 1 children 0, 2, 3 available -> 0b11101 = 0x1D
    # Content bitstream: root (0) + children 0 and 3 -> 0b10010 = 0x12
    var json_str = String(
        '{"buffers":[{"byteLength":16}],'
        + '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":1},{"buffer":0,"byteOffset":8,"byteLength":1}],'
        + '"tileAvailability":{"bitstream":0,"availableCount":4},'
        + '"contentAvailability":[{"bitstream":1,"availableCount":2}],'
        + '"childSubtreeAvailability":{"constant":0}}'
    )
    var jbytes = List[UInt8]()
    _append_str_bytes(jbytes, json_str)
    _pad_bytes(jbytes, 8, UInt8(32))
    var bin = List[UInt8](length=16, fill=UInt8(0))
    bin[0] = UInt8(0x1D)
    bin[8] = UInt8(0x12)

    var out = List[UInt8](capacity=24 + len(jbytes) + len(bin))
    _append_str_bytes(out, "subt")
    _append_u32_le(out, 1)
    _append_u64_le(out, len(jbytes))
    _append_u64_le(out, len(bin))
    for i in range(len(jbytes)):
        out.append(jbytes[i])
    for i in range(len(bin)):
        out.append(bin[i])
    return out^


# ---------------------------------------------------------------------------
# Pillar 1: Per-Node-Payload WorldRecipeGraph + BrushLevel CSG & .map Import
# ---------------------------------------------------------------------------


def test_pillar1_world_recipe_brush_csg_and_map_import() raises:
    # 1. Subtractive CSG carving (`brush_subtract`) opening a walkable doorway through a solid wall
    var lvl = BrushLevel("arena_csg")
    _ = lvl.add_box(Vec3(-4.0, 0.0, -0.5), Vec3(4.0, 4.0, 0.5), "concrete")
    var before_audit = audit_brush_sightline_and_clearance(lvl, Vec3(0.0, 0.0, -3.0), Vec3(0.0, 0.0, 3.0))
    assert_false(before_audit.direct_los, "Solid wall must block LOS before CSG subtraction")

    # Carve a 2m x 2.6m central doorway using a subtractive brush (`is_solid=False`)
    _ = lvl.add_subtractive_box(Vec3(-1.0, 0.0, -1.0), Vec3(1.0, 2.6, 1.0), "door_void")
    var csg_solids = lvl.compile_csg_solids()
    assert_true(len(csg_solids) >= 3, "Doorway subtraction should produce left, right, and lintel convex fragments")
    var after_audit = audit_brush_sightline_and_clearance(lvl, Vec3(0.0, 0.0, -3.0), Vec3(0.0, 0.0, 3.0))
    assert_true(after_audit.direct_los, "CSG-carved doorway must open direct LOS!")
    assert_true(after_audit.clearance_ok, "Observer and target positions must have standing clearance")

    # Direct brush_subtract unit check
    var frags = brush_subtract(lvl.brushes[0], lvl.brushes[1], 500)
    assert_true(len(frags) >= 3)
    var carved_mesh = lvl.build_mesh()
    assert_true(carved_mesh.triangle_count() >= 24)

    # 2. Quake / TrenchBroom Valve 220 `.map` roundtrip import
    var map_lvl = BrushLevel("quake_roundtrip")
    _ = map_lvl.add_box(Vec3(0.0, 0.0, 0.0), Vec3(6.0, 3.0, 4.0), "brick_red")
    _ = map_lvl.add_box(Vec3(8.0, 0.0, 0.0), Vec3(12.0, 4.0, 4.0), "steel_trim")
    map_lvl.add_entity("info_player_start", Vec3(2.0, 1.0, 2.0), "spawn_alpha", 90.0)
    var map_txt = map_lvl.to_valve220_map()
    var imported = import_quake_map_brushes(map_txt, "reimported")
    assert_equal(len(imported.brushes), 2)
    assert_equal(len(imported.entities), 1)
    assert_equal(imported.brushes[0].planes[0].material, "brick_red")
    assert_equal(imported.brushes[1].planes[0].material, "steel_trim")
    assert_true(imported.build_mesh().triangle_count() >= 24)

    # 3. Studio BrushToolState BRUSH_MODE_CSG + audit overlay hook
    var bt = BrushToolState()
    bt.active = True
    bt.set_mode(BRUSH_MODE_CSG)
    bt.radius_m = Float32(2.0)
    bt.sdf_subtractive = False
    _ = bt.apply_stamp(Vec3(0.0, 1.5, 0.0), Vec3(0.0, 1.0, 0.0))
    assert_equal(len(bt.csg_level.brushes), 1)
    var st_audit = bt.run_csg_sightline_clearance_audit(Vec3(0.0, 0.0, -5.0), Vec3(0.0, 0.0, 5.0))
    assert_true(bt.csg_audit_overlay_enabled)
    assert_false(st_audit.direct_los)
    bt.sdf_subtractive = True
    bt.radius_m = Float32(2.4)
    _ = bt.apply_stamp(Vec3(0.0, 1.5, 0.0), Vec3(0.0, 1.0, 0.0))
    var st_audit2 = bt.run_csg_sightline_clearance_audit(Vec3(0.0, 0.0, -5.0), Vec3(0.0, 0.0, 5.0))
    assert_true(st_audit2.direct_los, "Studio subtractive CSG stamp must carve sightline open")

    # 4. Per-node-payload WorldRecipeGraph (all 5 new node ops + topological caching)
    var graph = WorldRecipeGraph()
    var n_pt = graph.add_paged_terrain_node("km_terrain", tiles_x=2, tiles_z=2, tile_core=16, cell_size=4.0, height_scale=60.0, erosion_passes=1, seed=77)
    var n_br = graph.add_brush_level_node("whitebox_keep", lvl.copy(), seed=101)
    var n_urb = graph.add_urban_block_node("downtown_block", block_w=36.0, block_d=28.0, include_interiors=True, seed=202)

    var eco_in = List[Int]()
    eco_in.append(n_pt); eco_in.append(n_br); eco_in.append(n_urb)
    var n_eco = graph.add_ecology_node("temperate_forest", "temperate", generations=3, max_plants=120, seed=303, inputs=eco_in)

    var proxies = List[LayoutEntityProxy]()
    proxies.append(
        LayoutEntityProxy(
            entity_id=1,
            name="table",
            position=Vec3(0.0, 0.5, 0.0),
            rotation=Quat.identity(),
            scale=Vec3(1.0, 1.0, 1.0),
            local_half_extents=Vec3(1.0, 0.5, 0.6),
            movable=False,
        )
    )
    proxies.append(
        LayoutEntityProxy(
            entity_id=2,
            name="lamp",
            position=Vec3(0.0, 4.0, 0.0),
            rotation=Quat.identity(),
            scale=Vec3(1.0, 1.0, 1.0),
            local_half_extents=Vec3(0.2, 0.3, 0.2),
            movable=True,
        )
    )
    var constraints = List[LayoutConstraint]()
    constraints.append(LayoutConstraint.on_top_of(2, 1))
    var n_lay = graph.add_layout_solve_node("room_layout", proxies^, constraints^, seed=404)
    _ = n_lay

    var out1 = graph.evaluate()
    assert_equal(out1.nodes_recomputed, 5)
    assert_equal(out1.nodes_cached, 0)
    assert_true(out1.brush_level_mesh.triangle_count() >= 24)
    assert_true(out1.terrain_mesh.triangle_count() > 100)
    assert_true(out1.urban_block_mesh.triangle_count() > 100)
    assert_true(out1.layout_result.ok and len(out1.layout_result.transforms) == 1)
    assert_true(len(out1.ecology_result.plants) > 0)

    # Re-evaluate unchanged -> 100% cache hit!
    var out2 = graph.evaluate()
    assert_equal(out2.nodes_recomputed, 0)
    assert_equal(out2.nodes_cached, 5)

    # Mutate ONLY the ecology node's typed payload (`biome_name`) -> only n_eco recomputes!
    graph.nodes[n_eco].payload.biome_name = "boreal"
    var out3 = graph.evaluate()
    assert_equal(out3.nodes_recomputed, 1)
    assert_equal(out3.nodes_cached, 4)
    assert_equal(out3.ecology_result.biome_name, "boreal")
    print("[PASS] Pillar 1: WorldRecipeGraph per-node payloads, subtractive BrushLevel CSG & .map import")


# ---------------------------------------------------------------------------
# Pillar 2: Halo-Tiled 128x128 CDLOD PagedTerrainAtlas & Cross-Border Erosion
# ---------------------------------------------------------------------------


def test_pillar2_halo_cdlod_paged_terrain_atlas() raises:
    # Verify >2048 virtual sample resolution (18 x 128 + 1 = 2305 samples > 2048 ceiling!)
    var wide_atlas = PagedTerrainAtlas(18, 1, 128, 2, Float32(4.0))
    assert_true(wide_atlas.total_samples_x() > 2048, "PagedTerrainAtlas must exceed legacy 2048 cap!")
    assert_true(wide_atlas.world_size_x_m() > Float32(9000.0))

    # Build a 2x2 128x128 + 2-texel halo km-scale world (1024m x 1024m at 4m spacing)
    var atlas = PagedTerrainAtlas.generate_km_world(
        tiles_x=2, tiles_z=2, tile_core=128, halo=2, cell_size=Float32(4.0), height_scale=Float32(120.0), seed=1337
    )
    assert_equal(len(atlas.tiles), 4)
    assert_equal(atlas.tiles[0].core_size, 128)
    assert_equal(atlas.tiles[0].halo, 2)
    assert_equal(atlas.tiles[0].stride, 133)
    assert_true(atlas.max_border_seam_error() < Float32(1.0e-4), "Generated tile seams must match exactly")

    # Verify geological StrataColumn varies hardness vertically across sedimentary beds
    var sc = StrataColumn.default_sedimentary(42)
    var h_lo = sc.sample_strata_hardness(Float32(50.0), Float32(10.0), Float32(50.0))
    var h_mid = sc.sample_strata_hardness(Float32(50.0), Float32(48.0), Float32(50.0))
    assert_true(h_lo >= Float32(0.1) and h_lo <= Float32(1.0))
    assert_true(abs(h_lo - h_mid) > Float32(0.1), "Sedimentary strata must exhibit differential rock hardness")

    # Run cross-border strata-aware fluvial + hydraulic erosion with halo exchange
    var stats = atlas.erode_paged_atlas(passes=2, fluvial_iters_per_pass=2, hydraulic_droplets_per_tile=200, seed=2026)
    assert_true(stats.total_eroded > Float64(0.0), "Cross-border fluvial/hydraulic erosion must erode mass")
    assert_true(atlas.max_border_seam_error() < Float32(1.0e-4), "Post-erosion halo sync must leave 0.0 seam crack!")

    # CDLOD quadtree selection & skirted morphed mesh generation
    var cam = Vec3(Float32(64.0), Float32(80.0), Float32(64.0))
    var nodes = atlas.select_cdlod_nodes(cam, Float32(280.0), Float32(0.7))
    assert_true(len(nodes) >= 1)
    for ni in range(len(nodes)):
        assert_true(nodes[ni].morph_factor >= Float32(0.0) and nodes[ni].morph_factor <= Float32(1.0))

    var mesh_lod0 = atlas.tiles[0].build_lod_mesh(lod_level=0, morph_factor=Float32(0.35), skirt_depth=Float32(4.0))
    var mesh_lod2 = atlas.tiles[0].build_lod_mesh(lod_level=2, morph_factor=Float32(0.5), skirt_depth=Float32(4.0))
    assert_true(mesh_lod0.triangle_count() > mesh_lod2.triangle_count() * 4, "Coarser CDLOD must decimate triangles")
    var cdlod_mesh = atlas.build_cdlod_mesh(cam, Float32(280.0), Float32(4.0))
    assert_true(cdlod_mesh.triangle_count() > 500)

    # Extract tile TerrainField & 1:1 HeightfieldCollider
    var tf = atlas.extract_tile_terrain_field(0, 0)
    assert_equal(tf.nx, 129)
    var hf = tf.to_heightfield_collider()
    assert_equal(hf.nx, 129)
    print("[PASS] Pillar 2: Halo-tiled 128x128 CDLOD PagedTerrainAtlas & cross-border erosion/strata")


# ---------------------------------------------------------------------------
# Pillar 3: Competitive Ecology -> BiomeScatterGraph -> BotanySpeciesProfile
# ---------------------------------------------------------------------------


def test_pillar3_competitive_ecology_and_botany_profiles() raises:
    var ecfg = ErosionConfig.default_cfg(40)
    ecfg.iters = 20
    var eroded = simulate_fluvial_erosion(ecfg)

    # Competitive multi-decade succession in dense rainforest must exhibit light-competition self-thinning!
    var rain = simulate_forest_succession(eroded, "rainforest", generations=6, max_plants=500, seed=99)
    assert_true(len(rain.plants) > 40)
    assert_equal(rain.decades_simulated, 6)
    assert_true(rain.role_climax_count + rain.role_riparian_count + rain.role_understory_count > 0)
    # Check per-instance ecological phenotype fields (age, canopy_radius, light_exposure)
    var found_mature = False
    for i in range(len(rain.plants)):
        ref p = rain.plants[i]
        assert_true(p.age_years > Float32(0.0))
        assert_true(p.canopy_radius > Float32(0.1))
        assert_true(p.light_exposure > Float32(0.0) and p.light_exposure <= Float32(1.0))
        if p.age_years >= Float32(25.0):
            found_mature = True
    assert_true(found_mature, "Multi-decade succession must grow multi-decade mature trees")

    # Wire competitive succession -> BiomeScatterGraph respecting exclusion corridor
    var atlas = PagedTerrainAtlas.generate_km_world(1, 1, 24, 2, Float32(4.0), Float32(30.0), seed=55)
    var surf_mesh = atlas.tiles[0].build_lod_mesh(0, Float32(0.0), Float32(0.0))
    var bg = BiomeScatterGraph(123)
    var excl_center = Vec3(Float32(48.0), Float32(0.0), Float32(48.0))
    bg.add_exclusion(BiomeExclusionZone.disc_xz(excl_center, Float32(16.0)))
    var eco = bg.evaluate_with_succession(surf_mesh, "temperate", generations=5, max_plants=220, grid_res=24)
    assert_true(eco[0].total_count() > 10, "BiomeScatterGraph.evaluate_with_succession must place instances")
    for i in range(len(eco[0].instances)):
        ref inst = eco[0].instances[i]
        var dx = inst.pos.x - excl_center.x
        var dz = inst.pos.z - excl_center.z
        assert_true(dx * dx + dz * dz >= Float32(15.5 * 15.5), "Succession scatter must respect exclusion zone!")
        assert_true(inst.age_years > Float32(0.0) and inst.canopy_radius > Float32(0.0))

    # Verify all 8 climate biomes map cleanly to BotanySpeciesProfile + 3D foliage tree synthesis
    var bnames = biome_preset_names()
    assert_equal(len(bnames), 8)
    for bi in range(len(bnames)):
        var prof_c = species_profile_for_biome_role(bnames[bi], ROLE_CLIMAX)
        var prof_p = species_profile_for_biome_role(bnames[bi], ROLE_PIONEER)
        assert_true(prof_c.shade_tolerance > prof_p.shade_tolerance, "Climax species must be more shade-tolerant than pioneer")
        assert_true(prof_c.species_id != prof_p.species_id)

    var oak_prof = species_profile_for_biome_role("temperate", ROLE_CLIMAX)
    var young = build_species_foliage_tree(oak_prof, Float32(15.0), 42, Float32(1.0))
    var mature = build_species_foliage_tree(oak_prof, Float32(85.0), 42, Float32(0.85))
    assert_true(young[0].triangle_count() > 0 and young[1].triangle_count() > 0)
    assert_true(mature[0].triangle_count() > young[0].triangle_count(), "Mature tree must have richer branching than sapling")
    print("[PASS] Pillar 3: Competitive ecology -> BiomeScatterGraph -> 8-biome BotanySpeciesProfile")


# ---------------------------------------------------------------------------
# Pillar 4: Door-Carved Floorplans, 4-Sided ScopeBox CGA & Uncapped Trail WFC
# ---------------------------------------------------------------------------


def test_pillar4_floorplan_cga_and_uncapped_trail_wfc() raises:
    # 1. Uncapped >64-tile WfcGrid3D (80 distinct tile prototypes, pinning tile_id = 72 > 64!)
    var ts = WfcTileSet()
    for tid in range(80):
        # Tiles 0..79: ground-compatible plaza/house variants with distinct weights/names
        var role = WFC_ROLE_PLAZA if (tid % 2 == 0) else WFC_ROLE_HOUSE
        ts.add_tile(
            WfcTileDef.make(
                tid,
                "tile_" + String(tid),
                SOCK_PLAZA,
                SOCK_PLAZA,
                SOCK_AIR,
                SOCK_GROUND,
                SOCK_PLAZA,
                SOCK_PLAZA,
                Float32(1.0 + Float32(tid % 5) * Float32(0.2)),
                True,
                False,
                0,
                role,
            ),
            False,
        )
    assert_equal(len(ts.tiles), 80, "WfcTileSet must accept >64 tiles without clamping!")
    var wfc = WfcGrid3D(4, 1, 4, ts)
    assert_true(wfc.pin_cell_tile(2, 0, 2, 72), "Pinning tile_id=72 (>64) must succeed")
    var wres = wfc.solve(seed=777, max_backtracks=128)
    assert_true(wres.solved)
    assert_true(wfc.verify_adjacency(wres))
    assert_equal(wres.at(2, 0, 2), 72, "Pinned tile_id=72 must survive multi-word bitset solve!")

    # Verify undo-trail backtracking on a deliberately tricky socket constraint graph
    var trap_ts = WfcTileSet()
    # Tile 0: high weight, connects to socket 10 on +X, dead-end (socket 99 on -X so cannot be right neighbor of 0)
    trap_ts.add_tile(WfcTileDef.make(0, "trap", 10, 99, SOCK_AIR, SOCK_GROUND, SOCK_PLAZA, SOCK_PLAZA, 10.0, True, False, 0, WFC_ROLE_PLAZA), False)
    # Tile 1: connects cleanly with itself on all horizontal faces
    trap_ts.add_tile(WfcTileDef.make(1, "safe", SOCK_PLAZA, SOCK_PLAZA, SOCK_AIR, SOCK_GROUND, SOCK_PLAZA, SOCK_PLAZA, 1.0, True, False, 0, WFC_ROLE_PLAZA), False)
    var trap_wfc = WfcGrid3D(3, 1, 2, trap_ts)
    var trap_res = trap_wfc.solve(seed=13, max_backtracks=64)
    assert_true(trap_res.solved and trap_wfc.verify_adjacency(trap_res))

    # 2. Generative BSP door-carved FloorplanSpec
    var fp = generate_floorplan_for_footprint("civic_hall", Float32(16.0), Float32(12.0), Float32(3.4), 5, seed=42)
    var rep = validate_floorplan(fp)
    assert_true(rep.ok, "Generated floorplan must pass all 3 CAD audit tiers")
    assert_equal(rep.reachable_rooms, rep.total_rooms)
    assert_true(len(fp.doors) >= 5)
    var fp_mesh = floorplan_to_3d_mesh(fp, Float32(2.2))
    assert_true(fp_mesh.triangle_count() > 80)

    # 3. 4-sided ScopeBox CGA split/repeat/setback + interior coupling + UrbanBlock
    var sc = ScopeBox(Vec3(0.0, 0.0, 0.0), Vec3(14.0, 10.2, 12.0), Float32(0.0))
    var rx_list = List[Float32]()
    rx_list.append(Float32(1.0)); rx_list.append(Float32(2.0)); rx_list.append(Float32(1.0))
    var rz_list = List[Float32]()
    rz_list.append(Float32(1.0)); rz_list.append(Float32(1.0))
    var sx = sc.split_x(rx_list)
    var sz = sc.split_z(rz_list)
    var sb = sc.setback(Float32(1.5), Float32(1.5))
    var faces = sc.comp_side_faces()
    assert_equal(len(sx), 3)
    assert_equal(len(sz), 2)
    assert_equal(len(faces), 4)
    assert_true(sb.size.x < sc.size.x and sb.size.z < sc.size.z)

    var st = BuildingStyle()
    st.stories = 3
    var cga_b = eval_cga_building_facades(sc, st, include_interior=True, room_count=5, seed=88)
    assert_equal(len(cga_b.facade_scopes), 4)
    assert_true(cga_b.exterior_mesh.triangle_count() > 200)
    assert_true(cga_b.interior_mesh.triangle_count() > 60)
    assert_true(validate_floorplan(cga_b.floorplan).ok)

    var block = build_cga_urban_block(Vec3(0.0, 0.0, 0.0), Float32(40.0), Float32(30.0), True, seed=2026)
    assert_true(len(block.parcels) >= 2)
    assert_true(block.combined_mesh.triangle_count() > 400)

    # 4. Ear-clipped concave L-shaped urban roof extrusion
    var ds = CityDataset("concave_test", 35.45, 139.63)
    var l_bldg = CityBuilding("L_tower", "L Tower", "commercial", Float32(0.0), Float32(40.0), 0, 10)
    l_bldg.footprint_xz.append(Vec2(0.0, 0.0))
    l_bldg.footprint_xz.append(Vec2(20.0, 0.0))
    l_bldg.footprint_xz.append(Vec2(20.0, 8.0))
    l_bldg.footprint_xz.append(Vec2(8.0, 8.0))
    l_bldg.footprint_xz.append(Vec2(8.0, 20.0))
    l_bldg.footprint_xz.append(Vec2(0.0, 20.0))
    ds.buildings.append(l_bldg^)
    var ext = extrude_city_buildings_mesh(ds, 10)
    assert_true(ext[0].triangle_count() >= 16)
    print("[PASS] Pillar 4: Uncapped >64-tile trail WFC, 4-sided ScopeBox CGA & door-carved floorplans")


# ---------------------------------------------------------------------------
# Pillar 5: 6-Plane Frustum Culling, 3D Tiles 1.1 Formats, Metadata & Async JobPool
# ---------------------------------------------------------------------------


def test_pillar5_3dtiles_11_frustum_formats_metadata_and_async_streamer() raises:
    # 1. 6-plane frustum culling against OBB (`box`) and `sphere` tiles
    var tree = TilesetTree("/tmp")
    tree.valid = True
    tree.root = 0
    var root = TilesetNode(0, -1, 0)
    root.bv_kind = TILESET_BV_SPHERE
    root.enu_center = Vec3(0.0, 0.0, 0.0)
    root.enu_radius = Float32(500.0)
    root.bounds_valid = True
    root.geometric_error = 200.0
    root.refine = TILESET_REFINE_REPLACE
    root.children.append(1)
    root.children.append(2)

    var front = TilesetNode(1, 0, 1)
    front.bv_kind = TILESET_BV_BOX
    front.enu_center = Vec3(0.0, 10.0, -80.0)
    front.enu_obb_hx = Vec3(15.0, 0.0, 0.0)
    front.enu_obb_hy = Vec3(0.0, 15.0, 0.0)
    front.enu_obb_hz = Vec3(0.0, 0.0, 15.0)
    front.bounds_valid = True
    front.geometric_error = 4.0
    front.has_content = True
    front.resolved_uri = "https://cdn.flint.dev/tiles/front.b3dm"

    var behind = TilesetNode(2, 0, 1)
    behind.bv_kind = TILESET_BV_SPHERE
    behind.enu_center = Vec3(0.0, 10.0, 120.0)
    behind.enu_radius = Float32(15.0)
    behind.bounds_valid = True
    behind.geometric_error = 4.0
    behind.has_content = True
    behind.resolved_uri = "https://cdn.flint.dev/tiles/behind.b3dm"

    tree.nodes.append(root^)
    tree.nodes.append(front^)
    tree.nodes.append(behind^)

    var cam_pos = Vec3(0.0, 10.0, 0.0)
    var frustum = Frustum6.from_camera(cam_pos, Vec3(0.0, 10.0, -100.0), Vec3(0.0, 1.0, 0.0), Float32(1.0472), Float32(16.0 / 9.0))
    assert_true(is_tile_in_frustum(tree.nodes[1], frustum), "Front OBB tile must be inside frustum")
    assert_false(is_tile_in_frustum(tree.nodes[2], frustum), "Behind sphere tile must be culled!")

    var culled_sel = select_3dtiles_sse_culled(tree, cam_pos, frustum, Float32(1.0472), 1080, Float32(16.0))
    assert_equal(len(culled_sel), 1)
    assert_equal(culled_sel[0].node_id, 1)

    var res_mask = List[Bool](length=3, fill=False)
    var rep = select_3dtiles_sse_report_culled(tree, cam_pos, frustum, Float32(1.0472), 1080, Float32(16.0), res_mask)
    assert_equal(len(rep.active), 1)
    assert_true(rep.culled_count >= 1, "Culled report must track off-frustum pruned subtrees")

    # HTTP/HTTPS range-fetch planner
    var http_reqs = plan_3dtiles_http_requests(culled_sel, 4, 65536)
    assert_equal(len(http_reqs), 1)
    assert_true(http_reqs[0].is_https)
    assert_true(http_reqs[0].to_http_headers().find("Range: bytes=0-65535").or_else(-1) >= 0)

    # 2. OGC 3D Tiles 1.1 `.subtree` binary availability parser
    var subt_bytes = _make_binary_subtree_fixture()
    var subt = parse_3dtiles_subtree(subt_bytes, SUBTREE_SCHEME_QUADTREE, 2)
    assert_true(subt.valid)
    assert_equal(subt.available_tile_count, 4)
    assert_equal(subt.available_content_count, 2)
    assert_true(subt.is_tile_available(0, 0))
    assert_false(subt.is_tile_available(1, morton_2d(0, 0)))
    assert_true(subt.is_tile_available(1, morton_2d(1, 0)))
    var exp_uris = subt.expand_available_uris("content/{level}/{x}_{y}.glb")
    assert_equal(len(exp_uris), 2)

    # 3. `_BATCHID` + Batch Table & `EXT_structural_metadata` retention
    var glb_b1 = _make_minimal_glb_with_batchid(0.0, 0.0, 0.0, 1)
    var bt_ext = String(
        '{"propertyTables":[{"class":"building","count":2,"properties":{'
        + '"name":{"values":["Harbor Gate","Minato Tower"]},'
        + '"height_m":{"values":[42,296]}}}]}'
    )
    var b3dm_ext = _wrap_b3dm(glb_b1, '{"BATCH_LENGTH":2}', bt_ext)
    var parsed_b3 = parse_b3dm_with_metadata(b3dm_ext, "tower.b3dm")
    assert_true(parsed_b3[0])
    assert_equal(len(parsed_b3[2].vertex_batch_ids), 3)
    assert_equal(parsed_b3[2].batch_id_for_vertex(0), 1)
    assert_equal(parsed_b3[2].schema_class, "building")
    assert_equal(parsed_b3[2].query_feature_metadata(1, "name"), "Minato Tower")
    assert_equal(parsed_b3[2].query_feature_metadata(1, "height_m"), "296")
    var meta_web = export_3dtiles_metadata_json(parsed_b3[2])
    assert_true(meta_web.find("Minato Tower").or_else(-1) >= 0)

    # 4. `.pnts`, `.i3dm`, and `.cmpt` tile payload parsers
    var pnts_bytes = _make_pnts_fixture()
    var pnts_res = parse_pnts_payload(pnts_bytes, "scan.pnts")
    assert_true(pnts_res[0])
    assert_equal(pnts_res[1].point_count, 3)
    assert_equal(pnts_res[2].query_feature_metadata(1, "class"), "facade")
    assert_true(pnts_res[1].to_native_mesh().triangle_count() >= 9)

    var i3dm_bytes = _make_i3dm_fixture(glb_b1)
    var i3dm_res = parse_i3dm_payload(i3dm_bytes, "trees.i3dm")
    assert_true(i3dm_res[0])
    assert_equal(len(i3dm_res[2]), 2)
    assert_equal(i3dm_res[3].query_feature_metadata(0, "tree_id"), "oak_01")

    var cmpt_bytes = _make_cmpt_fixture(b3dm_ext, pnts_bytes)
    var cmpt_res = parse_cmpt_payload(cmpt_bytes, "combo.cmpt")
    assert_true(cmpt_res[0])
    assert_equal(len(cmpt_res[1]), 2)
    assert_equal(len(cmpt_res[2]), 2)

    # 5. Frame-budgeted async `JobPool` `AsyncTileStreamer` wired into `Stage3D`
    var tmp_dir = "/tmp/flint_v6_w3_async_tiles"
    assert_true(make_dirs(tmp_dir))
    var t0_path = tmp_dir + "/tile0.b3dm"
    var t1_path = tmp_dir + "/tile1.b3dm"
    var ts_path = tmp_dir + "/tileset.json"

    var b3_0 = _wrap_b3dm(
        _make_minimal_glb_with_batchid(-12.0, 0.0, 0.0, 0),
        '{"BATCH_LENGTH":1}',
        '{"district":["HarborWest"],"stories":[12]}',
    )
    var b3_1 = _wrap_b3dm(
        _make_minimal_glb_with_batchid(12.0, 0.0, 0.0, 0),
        '{"BATCH_LENGTH":1}',
        '{"district":["HarborEast"],"stories":[24]}',
    )
    assert_true(write_file_durable(t0_path, b3_0))
    assert_true(write_file_durable(t1_path, b3_1))

    var ts_json = String(
        '{"asset":{"version":"1.1"},"geometricError":500.0,"root":{'
        + '"boundingVolume":{"sphere":[0,0,0,80]},'
        + '"geometricError":200.0,"refine":"REPLACE","children":['
        + '{"boundingVolume":{"sphere":[-12,0,0,20]},"geometricError":2.0,"content":{"uri":"tile0.b3dm"}},'
        + '{"boundingVolume":{"sphere":[12,0,0,20]},"geometricError":2.0,"content":{"uri":"tile1.b3dm"}}]}}'
    )
    var ts_bytes = List[UInt8]()
    _append_str_bytes(ts_bytes, ts_json)
    assert_true(write_file_durable(ts_path, ts_bytes))

    # Direct AsyncTileStreamer parallel JobPool decode & 1-per-frame commit budget test
    var streamer = AsyncTileStreamer(max_commits_per_frame=1, worker_threads=2)
    streamer.enqueue_tile(1, t0_path, Float32(40.0))
    streamer.enqueue_tile(2, t1_path, Float32(35.0))
    var decoded_cnt = streamer.dispatch_decode_jobs()
    assert_equal(decoded_cnt, 2)
    assert_equal(streamer.total_batches_dispatched, 1)
    var frame1_commits = streamer.pop_frame_budgeted_commits()
    assert_equal(len(frame1_commits), 1, "Frame budget 1 must commit strictly 1 tile on frame 1")
    var frame2_commits = streamer.pop_frame_budgeted_commits()
    assert_equal(len(frame2_commits), 1, "Remaining decoded tile commits on frame 2")

    # End-to-end Stage3D async streaming + frame-budgeted commit + live metadata query
    var stage = Stage3D("v6 Async 3DTiles", width=128, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid = stage.add_3dtiles_tileset(ts_path, sse_threshold_px=Float32(16.0), max_resident_tiles=8)
    assert_true(tid >= 0)
    stage._set_tileset_commit_budget(tid, 1)
    stage.set_camera(Vec3(0.0, 20.0, 45.0), Vec3(0.0, 4.0, 0.0))

    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(stage.streaming_stats().resident_tile_count, 1, "Frame 1 commit budget must cap Stage3D to 1 tile")

    assert_true(stage.step(Float32(1.0 / 60.0)))
    assert_equal(stage.streaming_stats().resident_tile_count, 2, "Frame 2 commits the 2nd buffered async tile")

    var dist_val = stage._query_resident_tile_metadata(tid, 0, "district")
    assert_true(
        dist_val == "HarborWest" or dist_val == "HarborEast",
        "Stage3D must retain & query Batch Table metadata on resident tiles",
    )

    _ = remove_file(ts_path)
    _ = remove_file(t0_path)
    _ = remove_file(t1_path)
    print("[PASS] Pillar 5: 6-plane frustum culling, 3D Tiles 1.1 .subtree/.cmpt/.i3dm/.pnts, metadata & async JobPool streaming")


def main() raises:
    test_pillar1_world_recipe_brush_csg_and_map_import()
    test_pillar2_halo_cdlod_paged_terrain_atlas()
    test_pillar3_competitive_ecology_and_botany_profiles()
    test_pillar4_floorplan_cga_and_uncapped_trail_wfc()
    test_pillar5_3dtiles_11_frustum_formats_metadata_and_async_streamer()
    print("[PASS] test_flint_v6_w3_worlds_3dtiles (5/5 pillars verified)")
