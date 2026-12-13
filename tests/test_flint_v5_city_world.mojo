"""Flint v5 Regression Suite: GIS/PLATEAU City Importer, Twilight Facades, Drone Spline & Sunset Clouds."""
from std.math import abs
from std.testing import assert_equal, assert_true

from flint.assets.city_gis import (
    SUBTREE_SCHEME_QUADTREE,
    TileBatchMetadata,
    build_yokohama_bay_demo_city,
    enu_to_wgs84,
    pack_b3dm,
    parse_3dtiles_subtree,
    parse_3dtiles_tileset_uris,
    parse_b3dm_glb_payload,
    parse_citygml_buildings,
    parse_citygml_lod2_surfaces,
    parse_geojson_buildings,
    wgs84_to_enu,
)
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeModel
from flint.camera.spline_sequencer import (
    apply_velocity_motion_blur,
    build_waterfront_flyover_path,
    evaluate_drone_spline,
)
from flint.core.math import Mat4, Vec3
from flint.procedural.arch_kit import CGA_FACADE_WALL_OUTER_OFFSET_M, CGA_FACADE_WINDOWBOX_OFFSET_M
from flint.procedural.urban_twilight import (
    TwilightFacadeConfig,
    bake_twilight_facade_atlas,
    build_cga_urban_block,
    build_ferris_wheel_mesh,
    build_waterfront_props_mesh,
    extrude_city_buildings_mesh,
)
from flint.procedural.world_recipe import WorldRecipeGraph
from flint.render.city_web_export import (
    export_3dtiles_cmpt_metadata_json,
    export_3dtiles_metadata_json,
    export_plateau_twilight_web_html,
    export_plateau_twilight_web_html_with_metadata,
    export_twilight_city_web_html,
)
from flint.render.stage_material import StageMaterial, stage_material_signature
from flint.sketch.stage import Stage3D, StageStateResource
from flint.render.sunset_clouds import (
    SunsetSkyConfig,
    eval_sunset_sky_and_clouds,
    export_sunset_clouds_glsl,
    render_twilight_city_frame,
)


def test_wgs84_enu_and_gis_parsers() raises:
    # 1. Exact WGS84 <-> ENU metric round-trip around Yokohama Minato Mirai (35.4549N, 139.6314E)
    var enu = wgs84_to_enu(35.4569, 139.6334, 296.0, 35.4549, 139.6314, 0.0)
    assert_true(enu.x > Float32(150.0) and enu.x < Float32(210.0), "East displacement out of expected range")
    assert_true(enu.z < Float32(-190.0) and enu.z > Float32(-250.0), "North (-Z) displacement out of expected range")
    assert_true(abs(enu.y - Float32(296.0)) < Float32(0.5), "Altitude error too large")

    var back = enu_to_wgs84(enu, 35.4549, 139.6314, 0.0)
    assert_true(abs(back[0] - 35.4569) < 1e-5)
    assert_true(abs(back[1] - 139.6334) < 1e-5)
    assert_true(abs(back[2] - 296.0) < 0.1)

    # 2. GeoJSON FeatureCollection parser
    var geojson = (
        '{"type":"FeatureCollection","features":['
        '{"type":"Feature","properties":{"id":"Y1","name":"Landmark","measuredHeight":296.0},'
        '"geometry":{"type":"Polygon","coordinates":[[[139.6314,35.4549],[139.6320,35.4549],[139.6320,35.4554],[139.6314,35.4554],[139.6314,35.4549]]]}}]}'
    )
    var gds = parse_geojson_buildings(geojson)
    assert_equal(len(gds.buildings), 1)
    assert_true(abs(gds.buildings[0].height_m - Float32(296.0)) < Float32(0.1))
    assert_equal(len(gds.buildings[0].footprint_xz), 4)
    assert_true(gds.buildings[0].has_beacon)

    # 3. MLIT PLATEAU CityGML parser
    var citygml = (
        '<core:CityModel><core:cityObjectMember><bldg:Building gml:id="bldg_01">'
        '<bldg:measuredHeight uom="m">140.5</bldg:measuredHeight>'
        '<bldg:storeysAboveGround>31</bldg:storeysAboveGround>'
        '<gml:posList>35.4549 139.6314 0.0 35.4549 139.6320 0.0 35.4554 139.6320 0.0 35.4554 139.6314 0.0 35.4549 139.6314 0.0</gml:posList>'
        '</bldg:Building></core:cityObjectMember></core:CityModel>'
    )
    var cds = parse_citygml_buildings(citygml)
    assert_equal(len(cds.buildings), 1)
    assert_true(abs(cds.buildings[0].height_m - Float32(140.5)) < Float32(0.1))
    assert_equal(cds.buildings[0].stories, 31)
    assert_equal(len(cds.buildings[0].footprint_xz), 4)

    # 4. OGC 3D Tiles tileset.json URI extractor
    var tileset = '{"asset":{"version":"1.0"},"root":{"content":{"uri":"tiles/root.b3dm"},"children":[{"content":{"uri":"tiles/sub_0.glb"}}]}}'
    var uris = parse_3dtiles_tileset_uris(tileset)
    assert_equal(len(uris), 2)
    assert_equal(uris[0], "tiles/root.b3dm")
    assert_equal(uris[1], "tiles/sub_0.glb")

    # 5. OGC 3D Tiles binary `.b3dm` pack -> unwrap -> decode embedded `.glb` round-trip
    var built1 = extrude_city_buildings_mesh(gds, 1)
    var mdl1 = NativeModel()
    mdl1.meshes.append(built1[0].copy())
    var glb1 = encode_native_glb(mdl1)
    var b3dm = pack_b3dm(glb1, '{"BATCH_LENGTH":1,"RTC_CENTER":[0,0,0]}', '{"name":["Landmark"]}')
    var un = parse_b3dm_glb_payload(b3dm, "yokohama.b3dm")
    assert_true(un[0], "Failed to unwrap .b3dm binary 3D Tile")
    assert_equal(len(un[1].meshes), 1)
    assert_true(len(un[1].meshes[0].indices) // 3 >= 10)
    assert_true(un[2].find("RTC_CENTER") >= 0)
    assert_true(un[3].find("Landmark") >= 0)

    # 6. MLIT PLATEAU CityGML LOD2 WallSurface & RoofSurface exact 3D polygon parser
    var lod2_xml = (
        '<bldg:Building><bldg:boundedBy><bldg:WallSurface><gml:posList>'
        '35.4549 139.6314 0.0 35.4549 139.6320 0.0 35.4549 139.6320 45.0 35.4549 139.6314 45.0 35.4549 139.6314 0.0'
        '</gml:posList></bldg:WallSurface></bldg:boundedBy><bldg:boundedBy><bldg:RoofSurface><gml:posList>'
        '35.4549 139.6314 45.0 35.4549 139.6320 45.0 35.4554 139.6320 52.0 35.4554 139.6314 52.0'
        '</gml:posList></bldg:RoofSurface></bldg:boundedBy></bldg:Building>'
    )
    var l2 = parse_citygml_lod2_surfaces(lod2_xml)
    assert_equal(l2[1], 2)
    assert_equal(len(l2[0].indices) // 3, 4)

    # 7. Waterfront props mesh (piers, boats, roller coaster, elevated expressway)
    var props = build_waterfront_props_mesh()
    assert_true(len(props.indices) // 3 >= 200)


def test_2559_building_scale_and_twilight_facades() raises:
    var ds = build_yokohama_bay_demo_city(2559)
    assert_equal(len(ds.buildings), 2559)
    var built = extrude_city_buildings_mesh(ds, 2559)
    assert_true(len(built[0].positions) // 3 >= 40000)
    assert_true(len(built[0].indices) // 3 >= 25000)
    assert_true(len(built[1]) >= 200, "Expected rooftop aviation beacons on tall towers")

    var wheel = build_ferris_wheel_mesh()
    assert_true(len(wheel.indices) // 3 >= 90)

    var maps = bake_twilight_facade_atlas(128, 128, TwilightFacadeConfig.default_cfg())
    assert_equal(len(maps[0]), 128 * 128)
    assert_equal(len(maps[1]), 128 * 128)
    var lit_px = 0
    for i in range(len(maps[1])):
        if (maps[1][i] & 0x00FFFFFF) != 0:
            lit_px += 1
    assert_true(lit_px > 1500, "Twilight facade emissive atlas must have lit window pixels")


def test_drone_spline_sunset_clouds_and_waterfront_render() raises:
    var path = build_waterfront_flyover_path()
    assert_true(abs(path.duration_sec() - Float32(26.0)) < Float32(1e-3))

    var c0 = evaluate_drone_spline(path, Float32(0.5))
    var c2 = evaluate_drone_spline(path, Float32(14.0))
    var c4 = evaluate_drone_spline(path, Float32(25.5))
    assert_true(c0.pos.y < Float32(8.0), "Opening shot must skim low over bay water")
    assert_true(c0.speed_mps > Float32(15.0), "Opening water-skim shot must have forward velocity")
    assert_true(abs(c2.roll_deg) > Float32(5.0), "Mid-flight Ferris wheel swoop must bank cleanly")
    assert_true(c4.pos.y > Float32(250.0), "Closing climb must rise above Landmark Tower")

    # Sunset sky + cumulus cloud color sanity (warm horizon vs cool dusk zenith)
    var sky_cfg = SunsetSkyConfig.yokohama_dusk()
    var hor = eval_sunset_sky_and_clouds(Vec3(0.0, 0.03, -1.0), sky_cfg)
    var zen = eval_sunset_sky_and_clouds(Vec3(0.0, 0.95, -0.1), sky_cfg)
    assert_true(hor.x > hor.z + Float32(0.25), "Sunset horizon must glow warm orange/amber")
    assert_true(zen.z > zen.x, "Twilight zenith must be cool dusk blue")
    assert_true(export_sunset_clouds_glsl().find("evalFlintSunsetClouds") >= 0)

    # Full twilight city frame render + directional velocity motion blur
    var ds = build_yokohama_bay_demo_city(64)
    var frame_raw = render_twilight_city_frame(ds, c0, 128, 72, sky_cfg, False)
    var frame_blur = apply_velocity_motion_blur(frame_raw, 128, 72, c0.speed_mps, c0.pos.y, 7)
    assert_equal(len(frame_raw), 128 * 72)
    assert_equal(len(frame_blur), 128 * 72)
    # Verify non-trivial image variance & blur effect
    var diff_px = 0
    for i in range(len(frame_raw)):
        if frame_raw[i] != frame_blur[i]:
            diff_px += 1
    assert_true(diff_px > 200, "Velocity motion blur should streak foreground water pixels")

    # Self-contained 60 FPS WebGL2 300 ES twilight flyover exporter
    var web_html = export_twilight_city_web_html(ds, path)
    assert_true(web_html.byte_length() > 12000, "WebGL2 city HTML should be substantial")
    assert_true(web_html.find("const BUILDINGS=[") >= 0)
    assert_true(web_html.find("const SPLINE=[") >= 0)
    assert_true(web_html.find("uReflTex") >= 0)
    assert_true(web_html.find("webgl2-flint-city") >= 0)

    # Real MLIT PLATEAU 2024 LOD3 streaming WebGL2 exporter
    var plat_html = export_plateau_twilight_web_html("./plateau/manifest.json")
    assert_true(plat_html.byte_length() > 14000, "PLATEAU WebGL2 HTML should be substantial")
    assert_true(plat_html.find("webgl2-flint-plateau-lod3") >= 0)
    assert_true(plat_html.find("MANIFEST_URL") >= 0)
    assert_true(plat_html.find("uAlbedoTex") >= 0)
    assert_true(plat_html.find("renderOffline4kStill") >= 0)
    assert_true(plat_html.find("renderOffline1080pCinema") >= 0)


def test_urban_block_clean_atlases_and_3dtiles_web_picking() raises:
    # 1. #078 UrbanBlockOutput: no duplicate billboard_sign_mesh in combined_mesh, clean windowbox offset & atlases
    var blk = build_cga_urban_block(Vec3(0.0, 0.0, 0.0), Float32(42.0), Float32(34.0), True, 2026, Float32(0.0), True)
    assert_true(blk.windowbox_facade_mesh.triangle_count() > 0)
    assert_true(blk.billboard_sign_mesh.triangle_count() > 0)
    assert_true(blk.windowbox_albedo_tex_idx >= 0)
    assert_true(blk.windowbox_normal_tex_idx >= 0)
    assert_true(blk.windowbox_orm_tex_idx >= 0)
    assert_true(blk.windowbox_emissive_tex_idx >= 0)
    assert_equal(blk.windowbox_facade_mesh.texture, blk.windowbox_albedo_tex_idx)
    assert_equal(blk.windowbox_facade_mesh.normal_orm_texture, blk.windowbox_normal_tex_idx)
    assert_equal(blk.windowbox_facade_mesh.orm_texture, blk.windowbox_orm_tex_idx)
    assert_equal(blk.windowbox_facade_mesh.emissive_texture, blk.windowbox_emissive_tex_idx)
    # Verify combined_mesh does NOT duplicate billboard_sign_mesh triangles
    var blk_no_atlas = build_cga_urban_block(Vec3(0.0, 0.0, 0.0), Float32(42.0), Float32(34.0), True, 2026, Float32(0.0), False)
    assert_equal(blk.combined_mesh.triangle_count(), blk_no_atlas.combined_mesh.triangle_count())

    # 2. #067 Multi-child .cmpt metadata JSON + WebGL2 canvas click-pick & highlight hooks
    var m0 = TileBatchMetadata.parse_from_json('{"name":["TowerA","TowerB"],"height":[120,85]}', 2)
    var m1 = TileBatchMetadata.parse_from_json('{"name":["PodiumC"],"height":[24]}', 1)
    var metas = List[TileBatchMetadata]()
    metas.append(m0^)
    metas.append(m1^)
    var cmpt_json = export_3dtiles_cmpt_metadata_json(metas)
    assert_true(cmpt_json.find('"child_count":2') >= 0)
    assert_true(cmpt_json.find('"total_features":3') >= 0)
    assert_true(cmpt_json.find("TowerA") >= 0 and cmpt_json.find("PodiumC") >= 0)

    var ds = build_yokohama_bay_demo_city(16)
    var path = build_waterfront_flyover_path()
    var web_html = export_twilight_city_web_html(ds, path, "PickTest", "", cmpt_json)
    assert_true(web_html.find("window.flintPickFeatureAt=pickBuildingAtClient") >= 0)
    assert_true(web_html.find("window.flintShow3dTilesFeature") >= 0)
    assert_true(web_html.find("uHasSel") >= 0)
    var plat_html = export_plateau_twilight_web_html("./plateau/manifest.json", "PlatPick", "", cmpt_json)
    assert_true(plat_html.find("window.flintPickFeatureAt=pickPlateauAtClient") >= 0)
    assert_true(plat_html.find("uHighlight") >= 0)
    assert_true(plat_html.find("pickProg") >= 0)


def test_v12f_batchid_web_pick_unoccluded_emissive_cdlod_and_impostors() raises:
    # 1. #078 Windowbox offset cleanly clears half_ext + 0.13 solid cladding + StageMaterial.pending_emissive_px
    assert_true(
        CGA_FACADE_WINDOWBOX_OFFSET_M > CGA_FACADE_WALL_OUTER_OFFSET_M + Float32(0.01),
        "Windowbox offset must clear half_ext + 0.13 solid cladding",
    )
    var m_a = StageMaterial.pbr(Vec3(0.9, 0.9, 0.9))
    var sig_a = stage_material_signature(m_a)
    m_a.pending_emissive_px = List[UInt32](length=16, fill=UInt32(0xFFFFAA44))
    m_a.pending_emissive_w = 4
    m_a.pending_emissive_h = 4
    var sig_b = stage_material_signature(m_a)
    assert_true(sig_a != sig_b, "pending_emissive_px must participate in stage_material_signature")

    # 2. #067 Per-vertex _BATCHID picking in WebGL2 PICK_VS/PICK_FS + vertex_batch_ids JSON
    var m_batch = TileBatchMetadata.parse_from_json('{"name":["Tower0","Tower1"],"floors":[32,18]}', 2)
    m_batch.vertex_batch_ids.append(0)
    m_batch.vertex_batch_ids.append(0)
    m_batch.vertex_batch_ids.append(0)
    m_batch.vertex_batch_ids.append(1)
    m_batch.vertex_batch_ids.append(1)
    m_batch.vertex_batch_ids.append(1)
    var bjson = export_3dtiles_metadata_json(m_batch)
    assert_true(bjson.find('"vertex_batch_ids":[0,0,0,1,1,1]') >= 0)
    var html_b = export_plateau_twilight_web_html_with_metadata(m_batch, "./plateau/manifest.json")
    assert_true(html_b.find("layout(location=3) in float aBatchId;") >= 0)
    assert_true(html_b.find("flat out uint vPickId;") >= 0)
    assert_true(html_b.find("uUseBatchId") >= 0)
    assert_true(html_b.find("uBatchBase") >= 0)
    assert_true(html_b.find("uSelectedBatchId") >= 0)

    # 3. #077 Live GPU CDLOD ShaderIR morph uniform push + #015 Stage3D.submit_impostor_visbuffer
    var stage = Stage3D(width=128, height=96, headless=True)
    var g = WorldRecipeGraph()
    var pt_id = g.add_paged_terrain_node("km_terrain", 33)
    _ = g.set_param(pt_id, "tiles_x", Float32(2.0))
    _ = g.set_param(pt_id, "tiles_z", Float32(2.0))
    _ = g.set_param(pt_id, "tile_core", Float32(8.0))
    _ = g.set_param(pt_id, "cell_size", Float32(4.0))
    var def_m = StageMaterial.pbr(Vec3(0.5, 0.5, 0.45))
    _ = stage.add_world_recipe(g, def_m, def_m, def_m, def_m, def_m, def_m)
    var st_opt = stage.app.resources.get_ptr[StageStateResource]()
    assert_true(Bool(st_opt))
    ref st = st_opt.value()[unsafe_offset=0]
    assert_equal(len(st.paged_terrains), 1)
    assert_true(len(st.paged_terrains[0].active_tiles) > 0)
    assert_true(st.paged_terrains[0].gpu_morph_uniform_pushes > 0, "CDLOD tiles must bind live ShaderIR morph uniforms")

    var xforms = List[Mat4]()
    xforms.append(Mat4())
    var alb = List[UInt32](length=16, fill=UInt32(0xFF448844))
    var nrm = List[UInt32](length=16, fill=UInt32(0xFF8080FF))
    var dep = List[UInt32](length=16, fill=UInt32(0xFF808080))
    var ih = stage.submit_impostor_visbuffer(xforms, Float32(3.5), 4, alb, nrm, dep, 4)
    assert_true(ih >= 0)
    assert_equal(len(stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0].direct_impostor_draws), 1)


def main() raises:
    test_wgs84_enu_and_gis_parsers()
    test_2559_building_scale_and_twilight_facades()
    test_drone_spline_sunset_clouds_and_waterfront_render()
    test_urban_block_clean_atlases_and_3dtiles_web_picking()
    test_v12f_batchid_web_pick_unoccluded_emissive_cdlod_and_impostors()
    print("[PASS] test_flint_v5_city_world (5/5 tests)")
