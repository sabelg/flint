"""Flint v5 Regression Suite: GIS/PLATEAU City Importer, Twilight Facades, Drone Spline & Sunset Clouds."""
from std.ffi import external_call
from std.math import abs, cos, max, sin
from std.testing import assert_equal, assert_false, assert_true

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
from flint.assets.model import NativeMesh, NativeModel
from flint.camera.spline_sequencer import (
    apply_velocity_motion_blur,
    build_waterfront_flyover_path,
    evaluate_drone_spline,
)
from flint.core.math import Mat4, Quat, Vec2, Vec3
from flint.net.kex import ed25519_public_key
from flint.net.ws_transport import (
    TLS_CONTENT_APPLICATION_DATA,
    Tls13Session,
    tls13_build_server_hello,
    tls13_process_client_finished,
    tls13_unwrap_record,
    tls13_wrap_record,
)
from flint.physics.world import PhysicsWorld
from flint.platform.os import close_fd, make_dirs, remove_file, write_bytes
from flint.procedural.arch_kit import (
    CGA_FACADE_SHELL_Z_BIAS_M,
    CGA_FACADE_WALL_OUTER_OFFSET_M,
    CGA_FACADE_WALL_Z_M,
    CGA_FACADE_WINDOWBOX_OFFSET_M,
)
from flint.procedural.biome_scatter import BiomeInstance, BiomeLayerRule, BiomeScatterGraph, BiomeScatterResult
from flint.app.hot_reload import HotReloadTrustPolicyResource
from flint.procedural.botany import (
    SPECIES_FOLIAGE_CONIFER,
    SPECIES_FOLIAGE_PALM,
    species_profile_for_biome_role,
)
from flint.procedural.foliage import (
    EcologyBatchRenderer,
    eval_foliage_lod_dither_fade,
    eval_trample_stamp_spatial_offset,
)
from flint.procedural.forest_succession import ForestSuccessionResult, PLANT_LOD_DISSOLVE, PlantInstance
from flint.procedural.shapes import box, grid
from flint.procedural.terrain_graph import PagedTerrainAtlas, PagedTerrainTile
from flint.sketch.guest import Stage3D as GuestStage
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext
from flint.procedural.urban_twilight import (
    TwilightFacadeConfig,
    _build_parcel_windowbox_quads,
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
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import ScalableRenderer
from flint.render.stage_material import StageMaterial, stage_material_signature
from flint.procedural.foliage import SpeciesAssetCache
from flint.sketch.kits.procedural import add_world_recipe as guest_add_world_recipe
from flint.sketch.stage import (
    Stage3D,
    StageStateResource,
    _EcologyStreamEntry,
    _TileHttpCache,
    _ecology_impostor_bark_atlas,
    _ecology_impostor_sprig_atlas,
    _fetch_3dtiles_http_range,
    _stage3d_sketch_host_trust_policy,
    _tcp_recv_tls_record,
    _tcp_send_all,
    _update_ecology_stream,
    _update_paged_terrain_stream,
)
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
    assert_true(un[2].find("RTC_CENTER").or_else(-1) >= 0)
    assert_true(un[3].find("Landmark").or_else(-1) >= 0)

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
    assert_true(export_sunset_clouds_glsl().find("evalFlintSunsetClouds").or_else(-1) >= 0)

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
    assert_true(web_html.find("const BUILDINGS=[").or_else(-1) >= 0)
    assert_true(web_html.find("const SPLINE=[").or_else(-1) >= 0)
    assert_true(web_html.find("uReflTex").or_else(-1) >= 0)
    assert_true(web_html.find("webgl2-flint-city").or_else(-1) >= 0)

    # Real MLIT PLATEAU 2024 LOD3 streaming WebGL2 exporter
    var plat_html = export_plateau_twilight_web_html("./plateau/manifest.json")
    assert_true(plat_html.byte_length() > 14000, "PLATEAU WebGL2 HTML should be substantial")
    assert_true(plat_html.find("webgl2-flint-plateau-lod3").or_else(-1) >= 0)
    assert_true(plat_html.find("MANIFEST_URL").or_else(-1) >= 0)
    assert_true(plat_html.find("uAlbedoTex").or_else(-1) >= 0)
    assert_true(plat_html.find("renderOffline4kStill").or_else(-1) >= 0)
    assert_true(plat_html.find("renderOffline1080pCinema").or_else(-1) >= 0)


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
    assert_true(cmpt_json.find('"child_count":2').or_else(-1) >= 0)
    assert_true(cmpt_json.find('"total_features":3').or_else(-1) >= 0)
    assert_true(cmpt_json.find("TowerA").or_else(-1) >= 0 and cmpt_json.find("PodiumC").or_else(-1) >= 0)

    var ds = build_yokohama_bay_demo_city(16)
    var path = build_waterfront_flyover_path()
    var web_html = export_twilight_city_web_html(ds, path, "PickTest", "", cmpt_json)
    assert_true(web_html.find("window.flintPickFeatureAt=pickBuildingAtClient").or_else(-1) >= 0)
    assert_true(web_html.find("window.flintShow3dTilesFeature").or_else(-1) >= 0)
    assert_true(web_html.find("uHasSel").or_else(-1) >= 0)
    var plat_html = export_plateau_twilight_web_html("./plateau/manifest.json", "PlatPick", "", cmpt_json)
    assert_true(plat_html.find("window.flintPickFeatureAt=pickPlateauAtClient").or_else(-1) >= 0)
    assert_true(plat_html.find("uHighlight").or_else(-1) >= 0)
    assert_true(plat_html.find("pickProg").or_else(-1) >= 0)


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
    assert_true(bjson.find('"vertex_batch_ids":[0,0,0,1,1,1]').or_else(-1) >= 0)
    var html_b = export_plateau_twilight_web_html_with_metadata(m_batch, "./plateau/manifest.json")
    assert_true(html_b.find("layout(location=3) in float aBatchId;").or_else(-1) >= 0)
    assert_true(html_b.find("flat out uint vPickId;").or_else(-1) >= 0)
    assert_true(html_b.find("uUseBatchId").or_else(-1) >= 0)
    assert_true(html_b.find("uBatchBase").or_else(-1) >= 0)
    assert_true(html_b.find("uSelectedBatchId").or_else(-1) >= 0)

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


def _open_loopback_listener() -> Tuple[Int, Int]:
    var fd = Int(external_call["socket", Int32](Int32(2), Int32(1), Int32(0)))
    if fd < 0:
        return (-1, 0)
    var one = List[Int32](length=1, fill=Int32(1))
    _ = external_call["setsockopt", Int32](Int32(fd), Int32(1), Int32(2), one.unsafe_ptr(), UInt32(4))
    var addr = List[UInt8](length=16, fill=UInt8(0))
    addr[0] = UInt8(2)
    addr[4] = UInt8(127)
    addr[7] = UInt8(1)
    if external_call["bind", Int32](Int32(fd), addr.unsafe_ptr(), UInt32(16)) != Int32(0):
        close_fd(fd)
        return (-1, 0)
    if external_call["listen", Int32](Int32(fd), Int32(8)) != Int32(0):
        close_fd(fd)
        return (-1, 0)
    var bound = List[UInt8](length=16, fill=UInt8(0))
    var slen = List[UInt32](length=1, fill=UInt32(16))
    if external_call["getsockname", Int32](Int32(fd), bound.unsafe_ptr(), slen.unsafe_ptr()) != Int32(0):
        close_fd(fd)
        return (-1, 0)
    var port = (Int(bound[2]) << 8) | Int(bound[3])
    return (fd, port)


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _build_http_reply_for_req(
    req_str: String,
    tileset_json_bytes: List[UInt8],
    b3dm_bytes: List[UInt8],
) -> List[UInt8]:
    var payload = b3dm_bytes.copy()
    var ctype = String("application/octet-stream")
    if req_str.find("GET /tileset.json").or_else(-1) >= 0:
        payload = tileset_json_bytes.copy()
        ctype = String("application/json")
    var rpos = req_str.find("Range: bytes=").or_else(-1)
    if rpos >= 0:
        var rline_end = req_str.find("\r\n", rpos).or_else(-1)
        var rspec = String(req_str[byte=rpos + 13 : rline_end if rline_end >= 0 else req_str.byte_length()])
        var dash = rspec.find("-").or_else(-1)
        var s_lo = 0
        var s_hi = len(payload) - 1
        if dash > 0:
            var lo_str = String(rspec[byte=0:dash])
            var v = 0
            for b in lo_str.as_bytes():
                if b >= 48 and b <= 57:
                    v = v * 10 + Int(b - 48)
            s_lo = max(0, min(len(payload) - 1, v))
        if dash >= 0 and dash + 1 < rspec.byte_length():
            var hi_str = String(rspec[byte=dash + 1 : rspec.byte_length()])
            var v = 0
            var any_d = False
            for b in hi_str.as_bytes():
                if b >= 48 and b <= 57:
                    v = v * 10 + Int(b - 48)
                    any_d = True
            if any_d:
                s_hi = max(s_lo, min(len(payload) - 1, v))
        var slice_len = max(0, s_hi - s_lo + 1)
        var hdr = (
            "HTTP/1.1 206 Partial Content\r\n"
            + "Content-Type: " + ctype + "\r\n"
            + "Content-Range: bytes " + String(s_lo) + "-" + String(s_hi) + "/" + String(len(payload)) + "\r\n"
            + "Content-Length: " + String(slice_len) + "\r\n"
            + "Connection: close\r\n\r\n"
        )
        var out = _str_to_bytes(hdr)
        for i in range(s_lo, s_lo + slice_len):
            out.append(payload[i])
        return out^
    var hdr = (
        "HTTP/1.1 200 OK\r\n"
        + "Content-Type: " + ctype + "\r\n"
        + "Content-Length: " + String(len(payload)) + "\r\n"
        + "Connection: close\r\n\r\n"
    )
    var out = _str_to_bytes(hdr)
    for i in range(len(payload)):
        out.append(payload[i])
    return out^


def test_v13f_shared_cdlod_shader_ecology_8x8_tint_and_http_tls_206() raises:
    # 1. #077 ONE shared CDLOD surface shader per `_PagedTerrainStreamEntry` (reused across all tiles!)
    var stage = Stage3D(width=128, height=96, headless=True, tier=0)
    var ren_before = len(stage.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0].cpu_surface_shaders)
    var g = WorldRecipeGraph()
    var pt_id = g.add_paged_terrain_node("shared_cdlod_terrain", 77)
    _ = g.set_param(pt_id, "tiles_x", Float32(2.0))
    _ = g.set_param(pt_id, "tiles_z", Float32(2.0))
    _ = g.set_param(pt_id, "tile_core", Float32(8.0))
    _ = g.set_param(pt_id, "cell_size", Float32(4.0))
    var def_m = StageMaterial.pbr(Vec3(0.48, 0.44, 0.38))
    _ = stage.add_world_recipe(g, def_m, def_m, def_m, def_m, def_m, def_m)
    ref st = stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    ref ren = stage.app.resources.get_ptr[ScalableRenderer]().value()[unsafe_offset=0]
    assert_equal(len(st.paged_terrains), 1)
    assert_true(len(st.paged_terrains[0].active_tiles) >= 2, "expected >=2 streamed CDLOD tiles")
    var shared_sh = st.paged_terrains[0].shared_shader_id
    assert_true(shared_sh >= 0, "expected shared CDLOD shader handle")
    assert_true(
        ren.has_surface_shader_wpo(shared_sh),
        "shared CDLOD terrain shader must bind GPU MODEL_VERTEX WPO SPIR-V (#077)",
    )
    assert_true(
        len(ren.get_surface_shader_wpo_spirv(shared_sh)) > 0,
        "CDLOD WPO vertex SPIR-V must be cached on ScalableRenderer (#077)",
    )
    for ti in range(len(st.paged_terrains[0].active_tiles)):
        assert_equal(
            st.paged_terrains[0].active_tiles[ti].shader_id,
            shared_sh,
            "every streamed CDLOD tile must share the single shader handle",
        )
    assert_equal(
        len(ren.cpu_surface_shaders) - ren_before,
        1,
        "must register exactly ONE shared CDLOD shader per _PagedTerrainStreamEntry",
    )

    # 1b. #104 TrampleStamp 3D spatial offset & PLANT_LOD_DISSOLVE dither cross-fade
    var off_hit = eval_trample_stamp_spatial_offset(
        Vec3(1.0, 0.0, 0.0), Vec3(0.5, 0.0, 0.0), Float32(1.5), Float32(0.9), Vec2(1.0, 0.0)
    )
    assert_true(off_hit.x > Float32(0.05) and off_hit.y < Float32(-0.05), "trample inside sphere must bend outward & down")
    var off_high = eval_trample_stamp_spatial_offset(
        Vec3(1.0, 0.0, 0.0), Vec3(0.5, 12.0, 0.0), Float32(1.5), Float32(0.9), Vec2(1.0, 0.0)
    )
    assert_true(
        abs(off_high.x) < Float32(1.0e-5) and abs(off_high.y) < Float32(1.0e-5),
        "vertically distant TrampleStamp must not trample ground blades",
    )
    var mesh_hits = 0
    var imp_hits = 0
    for py in range(4):
        for px in range(4):
            var df = eval_foliage_lod_dither_fade(Float32(0.5), px, py)
            assert_true(df[0] != df[1], "dither crossfade must be complementary with zero gaps")
            if df[0]:
                mesh_hits += 1
            if df[1]:
                imp_hits += 1
    assert_equal(mesh_hits, 8)
    assert_equal(imp_hits, 8)
    var diss_scatter = BiomeScatterResult()
    diss_scatter.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 100.0),
            Quat.identity(),
            Vec3(1.0, 1.0, 1.0),
            0,
            0,
            -1,
            Vec3(1.0, 1.0, 1.0),
            Vec3(0.0, 1.0, 0.0),
            Float32(55.0),
            Float32(2.5),
            Float32(1.0),
        )
    )
    var diss_ebr = EcologyBatchRenderer()
    _ = diss_ebr.build_batches(diss_scatter, "temperate_forest", Vec3(0.0, 0.0, 0.0), Float32(80.0), Float32(120.0), 42, False)
    assert_equal(diss_ebr.dissolve_instance_count, 1)
    assert_equal(len(diss_ebr.batches), 1)
    assert_equal(diss_ebr.batches[0].lod_state, PLANT_LOD_DISSOLVE)
    assert_true(
        abs(diss_ebr.batches[0].instances[0].dissolve_factor - Float32(0.5)) < Float32(0.02),
        "PLANT_LOD_DISSOLVE midpoint must compute 0.5 dissolve_factor",
    )

    # 2. #079 Dynamic 8x8 64px impostors + live EcologyInstanceTransform.tint propagation into Stage3D materials
    var scatter = BiomeScatterResult()
    scatter.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 4.0),
            Quat.identity(),
            Vec3(1.0, 1.0, 1.0),
            0,
            0,
            -1,
            Vec3(1.6, 0.5, 0.2),  # strong autumn warm tint near camera (MESH LOD)
            Vec3(0.0, 1.0, 0.0),
            Float32(55.0),
            Float32(2.5),
            Float32(1.0),
            0,
        )
    )
    scatter.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 180.0),
            Quat.identity(),
            Vec3(1.0, 1.0, 1.0),
            0,
            0,
            -1,
            Vec3(0.3, 0.7, 1.8),  # frost blue tint far from camera (IMPOSTOR LOD)
            Vec3(0.0, 1.0, 0.0),
            Float32(55.0),
            Float32(2.5),
            Float32(1.0),
            0,
        )
    )
    var eco = _EcologyStreamEntry(99, "temperate", scatter^, EcologyBatchRenderer(), Float32(40.0), Float32(90.0), 42)
    ref ren_mut = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
    _update_ecology_stream(eco, Vec3(0.0, 2.0, 0.0), stage.app.world, ren_mut)
    assert_true(len(eco.batches.cache.assets) >= 1)
    assert_equal(eco.batches.cache.assets[0].impostor_grid_n, 8)
    assert_equal(eco.batches.cache.assets[0].impostor_dim, 512)
    var saw_warm_leaf = False
    var saw_cool_imp = False
    var orig_leaf_color_count = len(eco.batches.cache.assets[0].leaf_mesh.colors)
    var orig_leaf_r = Int(eco.batches.cache.assets[0].leaf_mesh.colors[0]) if orig_leaf_color_count >= 4 else -1
    assert_equal(len(eco.active_instance_tints), len(eco.active_entities))
    for ei in range(len(eco.active_entities)):
        var mrc_opt = stage.app.world.get_ptr[MeshRendererComponent](eco.active_entities[ei])
        if mrc_opt:
            ref mrc = mrc_opt.value()[unsafe_offset=0]
            var mesh_id = mrc.mesh_id
            var itint = eco.active_instance_tints[ei]
            var ct = mrc.instance_tint_rgb
            # Sole tint source is live `MeshRendererComponent.instance_tint_rgb` (zero double-darkening, #079)
            assert_true(
                abs(ct.x - itint.x) < Float32(1.0e-4)
                and abs(ct.y - itint.y) < Float32(1.0e-4)
                and abs(ct.z - itint.z) < Float32(1.0e-4),
                "MeshRendererComponent.instance_tint_rgb must match EcologyInstanceTransform.tint",
            )
            if ct.x > Float32(1.2) and ct.y < Float32(0.8) and ct.z < Float32(0.4):
                saw_warm_leaf = True
                if mesh_id >= 0 and mesh_id < len(ren_mut.cpu_meshes):
                    if orig_leaf_r >= 0 and len(ren_mut.cpu_meshes[mesh_id].colors) >= 4:
                        assert_equal(
                            Int(ren_mut.cpu_meshes[mesh_id].colors[0]),
                            orig_leaf_r,
                            "leaf mesh vertex colors must not be pre-multiplied by tint (zero double-darkening #079)",
                        )
            if ct.z > Float32(1.2) and ct.x < Float32(0.5):
                saw_cool_imp = True
                if mesh_id >= 0 and mesh_id < len(ren_mut.cpu_meshes) and len(ren_mut.cpu_meshes[mesh_id].colors) >= 4:
                    assert_equal(
                        Int(ren_mut.cpu_meshes[mesh_id].colors[0]),
                        230,
                        "impostor card vertex colors must stay untouched base (230,235,225) with zero double-darkening (#079)",
                    )
    assert_true(saw_warm_leaf, "near ecology MESH foliage must propagate EcologyInstanceTransform.tint via instance_tint_rgb")
    assert_true(saw_cool_imp, "far ecology IMPOSTOR mesh must propagate EcologyInstanceTransform.tint via instance_tint_rgb")

    # Verify static trunk_mid / leaf_mid are cached across camera moves with zero re-uploads (#079)
    assert_true(len(eco.cached_leaf_mids) >= 1 and eco.cached_leaf_mids[0] >= 0)
    var cached_trunk_before = eco.cached_trunk_mids[0]
    var cached_leaf_before = eco.cached_leaf_mids[0]
    _update_ecology_stream(eco, Vec3(4.0, 2.0, 0.0), stage.app.world, ren_mut)
    assert_equal(eco.cached_trunk_mids[0], cached_trunk_before, "trunk_mid must be cached across camera moves")
    assert_equal(eco.cached_leaf_mids[0], cached_leaf_before, "leaf_mid must be cached across camera moves")

    # 3. #067 Pure-Mojo HTTP/1.1 + Tls13Session `206 Partial Content` 3D Tiles Fetcher
    var cube_model = NativeModel()
    cube_model.meshes.append(box(Float32(6.0), Float32(8.0), Float32(6.0)))
    var glb = encode_native_glb(cube_model)
    var b3dm = pack_b3dm(glb, '{"BATCH_LENGTH":1}', '{"name":["RemoteTower"],"height":[42]}')
    assert_true(len(b3dm) > 40)
    var tileset_json = (
        '{"asset":{"version":"1.1"},"geometricError":500.0,"root":{'
        + '"boundingVolume":{"box":[0,4,0,6,0,0,0,6,0,0,0,6]},'
        + '"geometricError":100.0,"refine":"ADD",'
        + '"content":{"uri":"tile.b3dm"}}}'
    )
    var ts_bytes = _str_to_bytes(tileset_json)
    var pid_tag = String(external_call["getpid", Int32]())

    # 3a. Live loopback HTTP/1.1 server: serves 206 Partial Content + tileset.json + tile.b3dm
    var lst = _open_loopback_listener()
    assert_true(lst[0] >= 0 and lst[1] > 0)
    var http_fd = lst[0]
    var http_port = lst[1]
    var child_http = external_call["fork", Int32]()
    if child_http == Int32(0):
        # Handle 3 sequential HTTP/1.1 connections: (1) ranged 206, (2) tileset.json, (3) tile.b3dm
        for _ in range(3):
            var cfd = Int(external_call["accept", Int32](Int32(http_fd), Int(0), Int(0)))
            if cfd < 0:
                break
            var rbuf = List[UInt8](length=4096, fill=UInt8(0))
            var n = Int(external_call["recv", Int64](Int32(cfd), rbuf.unsafe_ptr(), Int64(4096), Int32(0)))
            if n > 0:
                var req_b = List[UInt8](capacity=n)
                for k in range(n):
                    req_b.append(rbuf[k])
                var reply = _build_http_reply_for_req(String(unsafe_from_utf8=req_b), ts_bytes, b3dm)
                _ = _tcp_send_all(cfd, reply)
            close_fd(cfd)
        close_fd(http_fd)
        external_call["_exit", NoneType](Int32(0))
    close_fd(http_fd)

    var cache_http = _TileHttpCache("/tmp/flint_v13f_http_cache_" + pid_tag)
    var tile_url = "http://127.0.0.1:" + String(http_port) + "/tile.b3dm"
    var r206 = _fetch_3dtiles_http_range(tile_url, 4, 15, cache_http)
    assert_true(r206[0], "HTTP/1.1 206 Partial Content fetch must succeed")
    assert_equal(r206[1], 206)
    assert_equal(len(r206[3]), 12)
    for bi in range(12):
        assert_equal(r206[3][bi], b3dm[4 + bi])
    assert_equal(cache_http.http_fetches, 1)
    assert_equal(cache_http.range_206_hits, 1)
    # Second identical fetch hits in-memory cache (0 extra network calls)
    var r206_cached = _fetch_3dtiles_http_range(tile_url, 4, 15, cache_http)
    assert_true(r206_cached[0] and len(r206_cached[3]) == 12)
    assert_equal(cache_http.http_fetches, 1)
    assert_equal(cache_http.cache_hits, 1)

    # End-to-end Stage3D.add_3dtiles_tileset over HTTP -> AsyncTileStreamer.planned_http_requests -> decoded tile!
    var ts_url = "http://127.0.0.1:" + String(http_port) + "/tileset.json"
    var t_handle = stage.add_3dtiles_tileset(ts_url, sse_threshold_px=Float32(4.0), max_resident_tiles=8)
    assert_true(t_handle >= 0, "remote http:// tileset.json must load into Stage3D")
    stage.set_camera(Vec3(0.0, 8.0, 24.0), Vec3(0.0, 4.0, 0.0), Float32(55.0))
    assert_true(stage.step(Float32(0.016)))
    var st_status = List[Int32](length=1, fill=Int32(0))
    _ = external_call["waitpid", Int32](child_http, st_status.unsafe_ptr(), Int32(0))
    ref st_after = stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    assert_equal(len(st_after.tilesets), 1)
    assert_true(st_after.tilesets[0].total_loads >= 1, "planned_http_requests must execute and commit remote tile")
    assert_true(st_after.tilesets[0].http_cache.http_fetches >= 1)

    # 3b. Live loopback HTTPS (Pure-Mojo Tls13Session) 206 Partial Content range fetch!
    var tlst = _open_loopback_listener()
    assert_true(tlst[0] >= 0 and tlst[1] > 0)
    var tls_fd = tlst[0]
    var tls_port = tlst[1]
    var tls_seed = List[UInt8](length=32, fill=UInt8(0x3A))
    var tls_pin = ed25519_public_key(tls_seed)
    var child_tls = external_call["fork", Int32]()
    if child_tls == Int32(0):
        var cfd = Int(external_call["accept", Int32](Int32(tls_fd), Int(0), Int(0)))
        if cfd >= 0:
            var srv = Tls13Session(is_server=True)
            if not srv.set_server_identity(tls_seed, "127.0.0.1"):
                external_call["_exit", NoneType](Int32(1))
            var ch = _tcp_recv_tls_record(cfd)
            if ch[0]:
                var sh = tls13_build_server_hello(srv, ch[2])
                if sh[0] and _tcp_send_all(cfd, sh[1]):
                    var cfin = _tcp_recv_tls_record(cfd)
                    if cfin[0] and tls13_process_client_finished(srv, cfin[2]):
                        var app_req = _tcp_recv_tls_record(cfd)
                        if app_req[0]:
                            var unw = tls13_unwrap_record(srv, app_req[2])
                            if unw[0]:
                                var req_s = String(unsafe_from_utf8=unw[2])
                                var reply = _build_http_reply_for_req(req_s, ts_bytes, b3dm)
                                var wrapped = tls13_wrap_record(srv, TLS_CONTENT_APPLICATION_DATA, reply)
                                _ = _tcp_send_all(cfd, wrapped)
            close_fd(cfd)
        close_fd(tls_fd)
        external_call["_exit", NoneType](Int32(0))
    close_fd(tls_fd)

    var cache_tls = _TileHttpCache("/tmp/flint_v13f_tls_cache_" + pid_tag, tls_peer_pubkey=tls_pin)
    var https_url = "https://127.0.0.1:" + String(tls_port) + "/secure.b3dm"
    var rt206 = _fetch_3dtiles_http_range(https_url, 2, 9, cache_tls)
    var st_tls = List[Int32](length=1, fill=Int32(0))
    _ = external_call["waitpid", Int32](child_tls, st_tls.unsafe_ptr(), Int32(0))
    assert_true(rt206[0], "HTTPS Tls13Session 206 Partial Content fetch must succeed")
    assert_equal(rt206[1], 206)
    assert_equal(len(rt206[3]), 8)
    for bi in range(8):
        assert_equal(rt206[3][bi], b3dm[2 + bi])
    assert_equal(cache_tls.range_206_hits, 1)
    var rotated = cache_tls.copy()
    rotated.tls_peer_pubkey[0] ^= UInt8(1)
    assert_false(_fetch_3dtiles_http_range(https_url, 2, 9, rotated)[0], "a different pin must miss both caches")
    assert_equal(rotated.cache_hits, 0)
    assert_true(_fetch_3dtiles_http_range(https_url, 2, 9, cache_tls)[0])
    assert_equal(cache_tls.cache_hits, 1)


def test_v14f_terrain_eviction_morph_and_clipped_windowboxes() raises:
    # 1. #077 Paged terrain tile eviction reclaims GPU meshes (`renderer.remove_mesh`) and
    #    updates per-tile `morph_factor` without clobbering the shared shader UBO!
    var stage = Stage3D(width=96, height=64, headless=True, tier=0)
    var g = WorldRecipeGraph()
    var pt_id = g.add_paged_terrain_node("evict_cdlod_terrain", 88)
    _ = g.set_param(pt_id, "tiles_x", Float32(4.0))
    _ = g.set_param(pt_id, "tiles_z", Float32(4.0))
    _ = g.set_param(pt_id, "tile_core", Float32(8.0))
    _ = g.set_param(pt_id, "cell_size", Float32(4.0))
    var def_m = StageMaterial.pbr(Vec3(0.42, 0.48, 0.36))
    _ = stage.add_world_recipe(g, def_m, def_m, def_m, def_m, def_m, def_m)

    ref st = stage.app.resources.get_ptr_mut[StageStateResource]().value()[unsafe_offset=0]
    ref ren = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
    ref phys = stage.app.resources.get_ptr_mut[PhysicsWorld]().value()[unsafe_offset=0]
    assert_equal(len(st.paged_terrains), 1)
    # Use tight LOD base range so moving camera far away collapses fine tiles & triggers eviction
    st.paged_terrains[0].streamer.lod_range_base = Float32(18.0)
    _update_paged_terrain_stream(st.paged_terrains[0], Vec3(0.0, 4.0, 0.0), stage.app.world, ren, phys)
    var initial_mids = List[Int]()
    for ti in range(len(st.paged_terrains[0].active_tiles)):
        var mid = st.paged_terrains[0].active_tiles[ti].mesh_id
        initial_mids.append(mid)
        assert_true(mid >= 0 and mid < len(ren.cpu_mesh_live) and ren.cpu_mesh_live[mid])
    assert_true(len(initial_mids) > 0)

    # Move camera across the paged terrain atlas to evict old tiles
    _update_paged_terrain_stream(st.paged_terrains[0], Vec3(220.0, 4.0, 220.0), stage.app.world, ren, phys)
    var evicted_and_reclaimed = 0
    for ii in range(len(initial_mids)):
        var old_mid = initial_mids[ii]
        var still_active = False
        for ti in range(len(st.paged_terrains[0].active_tiles)):
            if st.paged_terrains[0].active_tiles[ti].mesh_id == old_mid:
                still_active = True
                break
        if not still_active:
            assert_false(
                ren.cpu_mesh_live[old_mid],
                "evicted paged terrain tile mesh_id must be reclaimed via renderer.remove_mesh",
            )
            evicted_and_reclaimed += 1
    assert_true(evicted_and_reclaimed > 0, "expected at least one paged terrain tile to be evicted and reclaimed")
    stage.app.shutdown()

    # 2. #078 Clipped aperture windowboxes recessed at `wall_z - 0.015 m` behind mullions/cladding
    #    and strictly clipped against `bldg.portals` (zero cladding or portal occlusion!)
    var blk = build_cga_urban_block(Vec3(0.0, 0.0, 0.0), Float32(40.0), Float32(32.0), True, 2026, Float32(0.0), True)
    assert_true(len(blk.parcels) > 0 and len(blk.buildings) == len(blk.parcels))
    var wb = blk.windowbox_facade_mesh.copy()
    # Per-bay recessed apertures produce strictly more than 4 quads (= 8 tris) per parcel!
    assert_true(
        wb.triangle_count() > len(blk.parcels) * 8,
        "windowboxes must be per-bay recessed apertures, not 4 full-facade sheets",
    )
    var expected_recess = CGA_FACADE_SHELL_Z_BIAS_M + (CGA_FACADE_WALL_Z_M - Float32(0.015))
    var outer_cladding = CGA_FACADE_WALL_OUTER_OFFSET_M
    assert_true(expected_recess < outer_cladding - Float32(0.05))
    # Verify every quad of parcel 0's recessed windowbox mesh sits strictly behind cladding & outside portals
    ref p0 = blk.parcels[0]
    ref b0 = blk.buildings[0]
    var p0_w = max(Float32(6.0), p0.width_m)
    var p0_d = max(Float32(6.0), p0.depth_m)
    var p0_hw = p0_w * Float32(0.5)
    var p0_hd = p0_d * Float32(0.5)
    var p0_cy = cos(p0.yaw_rad)
    var p0_sy = sin(p0.yaw_rad)
    var p0_wb = _build_parcel_windowbox_quads(p0, Float32(3.4), b0.portals)
    assert_true(p0_wb.triangle_count() > 8)
    for vi in range(p0_wb.vertex_count()):
        var dx = p0_wb.positions[vi * 3 + 0] - p0.origin.x
        var dz = p0_wb.positions[vi * 3 + 2] - p0.origin.z
        # Inverse of `_transform_urban_mesh`: lx = dx*cy - dz*sy, lz = dx*sy + dz*cy
        var lx = dx * p0_cy - dz * p0_sy
        var lz = dx * p0_sy + dz * p0_cy
        var max_plane = max(abs(lx) - p0_hw, abs(lz) - p0_hd)
        assert_true(
            max_plane < outer_cladding - Float32(0.02),
            "recessed windowbox vertex must lie strictly behind exterior cladding outer plane",
        )
    # Verify zero quad centroids fall inside any portal on parcel-local face 0 (+Z)
    for tri in range(0, p0_wb.triangle_count(), 2):
        var i0 = Int(p0_wb.indices[tri * 3 + 0])
        var i1 = Int(p0_wb.indices[tri * 3 + 1])
        var i2 = Int(p0_wb.indices[tri * 3 + 2])
        var dx = (p0_wb.positions[i0 * 3] + p0_wb.positions[i1 * 3] + p0_wb.positions[i2 * 3]) / Float32(3.0) - p0.origin.x
        var cy = (p0_wb.positions[i0 * 3 + 1] + p0_wb.positions[i1 * 3 + 1] + p0_wb.positions[i2 * 3 + 1]) / Float32(3.0) - p0.origin.y
        var dz = (p0_wb.positions[i0 * 3 + 2] + p0_wb.positions[i1 * 3 + 2] + p0_wb.positions[i2 * 3 + 2]) / Float32(3.0) - p0.origin.z
        var cx = dx * p0_cy - dz * p0_sy
        var cz = dx * p0_sy + dz * p0_cy
        if cz > p0_hd:
            for pi in range(len(b0.portals)):
                ref pr = b0.portals[pi]
                if pr.face == 0:
                    var inside_u = abs(cx - pr.center_u) < pr.width_m * Float32(0.48)
                    var inside_y = cy > pr.y_bottom + Float32(0.05) and cy < pr.y_bottom + pr.height_m - Float32(0.05)
                    assert_false(inside_u and inside_y, "windowbox quad must be clipped out of +Z portal openings")


def test_v16f_terrain_diagonal_zero_ecology_leak_and_guest_bridge() raises:
    # 1. #077 PagedTerrainTile.build_lod_mesh odd-odd morph interpolation matches (i01, i10) diagonal
    var tile = PagedTerrainTile(0, 0, core_size=8, halo=1, cell_size=Float32(2.0))
    for bz in range(tile.stride):
        for bx in range(tile.stride):
            var cx = bx - tile.halo
            var cz = bz - tile.halo
            # Saddle heightfield: h(0,0)=0, h(2,0)=0, h(0,2)=0, h(2,2)=12 -> (h00+h11)/2 = 6 vs (h01+h10)/2 = 0
            # At (cx=1, cz=1): h00=h(0,0)=0, h10=h(2,0)=4, h01=h(0,2)=4, h11=h(2,2)=20
            # Using h(x,z) = (x+z) + 2*x*z makes (h00+h11)/2 = (0+12)/2=6 while (h01+h10)/2 = (2+2)/2=2!
            var fx = Float32(cx)
            var fz = Float32(cz)
            tile.heights[tile.buf_idx(bx, bz)] = fx + fz + Float32(2.0) * fx * fz
    var mesh_morphed = tile.build_lod_mesh(lod_level=0, morph_factor=Float32(1.0))
    # Core vertex (cx=1, cz=1) is at index 1 * (8 + 1) + 1 = 10
    var y_11 = mesh_morphed.positions[10 * 3 + 1]
    var h01 = tile.heights[tile.core_idx(0, 2)]  # 0 + 2 + 0 = 2.0
    var h10 = tile.heights[tile.core_idx(2, 0)]  # 2 + 0 + 0 = 2.0
    var expected_diag = (h01 + h10) * Float32(0.5)
    assert_true(
        abs(y_11 - expected_diag) < Float32(1.0e-4),
        "odd-odd CDLOD morph must interpolate across the (i01, i10) triangulation diagonal",
    )

    # 2. #079 Zero ecology material leaks across repeated >2.5m camera moves + per-instance dissolve_factor via instance_param
    var stage = Stage3D(width=96, height=64, headless=True, tier=0)
    var scatter = BiomeScatterResult()
    scatter.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 45.0),
            Quat.identity(),
            Vec3(1.0, 1.0, 1.0),
            0, 0, -1,
            Vec3(1.0, 1.0, 1.0),
            Vec3(0.0, 1.0, 0.0),
            Float32(55.0), Float32(2.5), Float32(1.0), 0,
        )
    )
    scatter.instances.append(
        BiomeInstance(
            Vec3(0.0, 0.0, 150.0),
            Quat.identity(),
            Vec3(1.0, 1.0, 1.0),
            0, 0, -1,
            Vec3(1.0, 1.0, 1.0),
            Vec3(0.0, 1.0, 0.0),
            Float32(55.0), Float32(2.5), Float32(1.0), 0,
        )
    )
    var eco = _EcologyStreamEntry(101, "temperate", scatter^, EcologyBatchRenderer(), Float32(40.0), Float32(80.0), 77)
    ref ren = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
    _update_ecology_stream(eco, Vec3(0.0, 2.0, 0.0), stage.app.world, ren)
    var mat_count_after_warmup = len(ren.materials)
    var saw_dissolve_param = False
    for ei in range(len(eco.active_entities)):
        var mrc_opt = stage.app.world.get_ptr[MeshRendererComponent](eco.active_entities[ei])
        if mrc_opt and mrc_opt.value()[unsafe_offset=0].instance_param > Float32(0.01):
            saw_dissolve_param = True
    assert_true(saw_dissolve_param, "dissolve_factor must be passed per-instance via MeshRendererComponent.instance_param")
    # Move camera by >2.5m six times across the dissolve band -> material count MUST NOT grow!
    for step in range(1, 7):
        _update_ecology_stream(eco, Vec3(0.0, 2.0, Float32(step * 4)), stage.app.world, ren)
    assert_equal(
        len(ren.materials),
        mat_count_after_warmup,
        "repeated >2.5m camera moves must not leak or register new ecology materials",
    )
    stage.app.shutdown()

    # 3. #104 Slim guest.mojo `add_world_recipe` routes cleanly through SketchHostBridgeV6Ext
    var host = SketchHostContext(width=96, height=64, headless=True, tier=0)
    host._sync_bridge_addr()
    var bridge = host.stage.app.resources.get_ptr[SketchHostBridgeResource]().value()
    var guest = GuestStage._borrowed(Int(bridge), 0, 0)
    var wg = WorldRecipeGraph()
    var t_id = wg.add_paged_terrain_node("guest_bridge_terrain", 17)
    _ = wg.set_param(t_id, "tiles_x", Float32(2.0))
    _ = wg.set_param(t_id, "tiles_z", Float32(2.0))
    _ = wg.set_param(t_id, "tile_core", Float32(8.0))
    var gm = StageMaterial.pbr(Vec3(0.45, 0.5, 0.4))
    var spawned = guest_add_world_recipe(guest, wg, gm, gm, gm, gm, gm, gm)
    assert_true(len(spawned.paged_terrain_atlas.tiles) >= 1, "kits.procedural.add_world_recipe via V6Ext bridge must spawn paged terrain")
    ref hst = host.stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    assert_equal(len(hst.paged_terrains), 1)
    host.shutdown()


def test_v17f_block_lod_diagonal_shade_tint_zero_clone_and_scatter_biome() raises:
    # 1. #077 PagedTerrainAtlas.build_block_lod_mesh odd-odd morph matches (h01 + h10) * 0.5 diagonal
    var atlas = PagedTerrainAtlas(tiles_x=2, tiles_z=2, tile_core=8, halo=1, cell_size=Float32(2.0))
    var tile_span = Float32(atlas.tile_core) * atlas.cell_size
    for tz in range(atlas.tiles_z):
        for tx in range(atlas.tiles_x):
            var ti = atlas.tile_index(tx, tz)
            ref tile = atlas.tiles[ti]
            for bz in range(tile.stride):
                for bx in range(tile.stride):
                    var wx = atlas.origin.x + Float32(tx) * tile_span + Float32(bx - tile.halo) * atlas.cell_size
                    var wz = atlas.origin.z + Float32(tz) * tile_span + Float32(bz - tile.halo) * atlas.cell_size
                    # Saddle surface h(x,z) = 0.25*x + 0.25*z + 0.125*x*z where (h01+h10)/2 != (h00+h10+h01+h11)/4
                    tile.heights[tile.buf_idx(bx, bz)] = (
                        Float32(0.25) * wx + Float32(0.25) * wz + Float32(0.125) * wx * wz
                    )
    var blk_base = atlas.build_block_lod_mesh(0, 0, span_tiles=2, lod_level=1, morph_factor=Float32(0.0))
    var blk_morph = atlas.build_block_lod_mesh(0, 0, span_tiles=2, lod_level=1, morph_factor=Float32(1.0))
    # quads_x = quads_z = 8 -> nx = 9, odd-odd vertex (ix=1, iz=1) at index 1*9 + 1 = 10
    var nx = 9
    var h01 = blk_base.positions[(2 * nx + 0) * 3 + 1]
    var h10 = blk_base.positions[(0 * nx + 2) * 3 + 1]
    var h00 = blk_base.positions[(0 * nx + 0) * 3 + 1]
    var h11 = blk_base.positions[(2 * nx + 2) * 3 + 1]
    var expected_diag = (h01 + h10) * Float32(0.5)
    var wrong_avg4 = (h00 + h10 + h01 + h11) * Float32(0.25)
    assert_true(abs(expected_diag - wrong_avg4) > Float32(0.5), "saddle test must separate diag vs 4-corner avg")
    var morphed_y = blk_morph.positions[(1 * nx + 1) * 3 + 1]
    assert_true(
        abs(morphed_y - expected_diag) < Float32(1.0e-3),
        "PagedTerrainAtlas.build_block_lod_mesh odd-odd morph must match (h01 + h10) * 0.5",
    )

    # 2. #079 EcologyBatchRenderer.build_batches(ForestSuccessionResult) computes light_exposure shade tint
    var forest = ForestSuccessionResult("temperate")
    forest.plants.append(PlantInstance(Float32(0.0), Float32(0.0), Float32(5.0), Float32(1.0), Float32(0.0), 0, 1, 0, Float32(45.0), Float32(3.0), Float32(1.0)))
    forest.plants.append(PlantInstance(Float32(4.0), Float32(0.0), Float32(5.0), Float32(1.0), Float32(0.0), 0, 1, 0, Float32(45.0), Float32(3.0), Float32(0.1)))
    var ebr = EcologyBatchRenderer()
    assert_true(ebr.build_batches(forest, Vec3(0.0, 2.0, 0.0), Float32(80.0), Float32(120.0), 42, False) >= 1)
    assert_equal(len(ebr.batches[0].instances), 2)
    var sun_t = ebr.batches[0].instances[0].tint
    var shade_t = ebr.batches[0].instances[1].tint
    assert_true(
        abs(sun_t.x - shade_t.x) + abs(sun_t.y - shade_t.y) + abs(sun_t.z - shade_t.z) > Float32(0.02),
        "EcologyBatchRenderer(ForestSuccessionResult) must modulate shade tint by light_exposure",
    )

    # 3. #079 Zero tint material cloning across diverse tints + Stage3D.scatter_biome unified on _EcologyStreamEntry
    var stage = Stage3D(width=96, height=64, headless=True, tier=0)
    var sc_div = BiomeScatterResult()
    for k in range(6):
        var fk = Float32(k)
        sc_div.instances.append(
            BiomeInstance(
                Vec3(fk * Float32(3.0), Float32(0.0), Float32(10.0) + fk * Float32(2.0)),
                Quat.identity(),
                Vec3(1.0, 1.0, 1.0),
                0, 0, -1,
                Vec3(Float32(0.4) + fk * Float32(0.2), Float32(0.9) - fk * Float32(0.08), Float32(0.3) + fk * Float32(0.15)),
                Vec3(0.0, 1.0, 0.0),
                Float32(45.0), Float32(2.0), Float32(0.2) + fk * Float32(0.15), 0,
            )
        )
    var eco = _EcologyStreamEntry(202, "temperate", sc_div^, EcologyBatchRenderer(), Float32(40.0), Float32(80.0), 42)
    ref ren = stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[unsafe_offset=0]
    _update_ecology_stream(eco, Vec3(0.0, 2.0, 0.0), stage.app.world, ren)
    var mats_after_first = len(ren.materials)
    for k in range(len(eco.scatter.instances)):
        var fk = Float32(k)
        eco.scatter.instances[k].tint = Vec3(Float32(1.5) - fk * Float32(0.15), Float32(0.4) + fk * Float32(0.1), Float32(1.2) - fk * Float32(0.1))
    eco.dirty = True
    _update_ecology_stream(eco, Vec3(0.0, 2.0, 6.0), stage.app.world, ren)
    assert_equal(len(ren.materials), mats_after_first, "zero material cloning when ecology instance tints change")

    # Stage3D.scatter_biome routes cleanly through _EcologyStreamEntry
    var surf = grid(Float32(32.0), Float32(32.0), 4, 4)
    var graph = BiomeScatterGraph(seed=77)
    var layer = BiomeLayerRule.make("oak_layer", 0, target_count=8, exclusion_radius=Float32(1.5))
    _ = graph.add_layer(layer^)
    var lmeshes = List[NativeMesh]()
    lmeshes.append(box(Float32(1.0), Float32(2.0), Float32(1.0)))
    var lmats = List[StageMaterial]()
    lmats.append(StageMaterial.pbr(Vec3(0.3, 0.55, 0.25)))
    var sb_res = stage.scatter_biome(graph, surf, lmeshes, lmats)
    assert_equal(len(sb_res[0]), 1)
    assert_true(sb_res[0][0] >= 0, "scatter_biome must return valid _EcologyStreamEntry handle")
    ref st_after = stage.app.resources.get_ptr[StageStateResource]().value()[unsafe_offset=0]
    assert_equal(len(st_after.ecology_streams), 1, "scatter_biome must register a live _EcologyStreamEntry")
    assert_true(len(st_after.ecology_streams[0].active_entities) > 0)
    stage.app.shutdown()


def test_v19f_ecology_impostor_sprig_atlas_and_stage_trust_roots() raises:
    # 1. #079 Ecology impostor sprig/bark atlas extraction & species impostor bake helper
    var oak_prof = species_profile_for_biome_role("temperate", 0)
    var oak_atlas = _ecology_impostor_sprig_atlas(oak_prof)
    assert_equal(oak_atlas[1], 512)
    assert_equal(oak_atlas[2], 512)
    assert_equal(len(oak_atlas[0]), 512 * 512)
    var oak_opaque = 0
    var oak_trans = 0
    for i in range(len(oak_atlas[0])):
        var alpha = (oak_atlas[0][i] >> UInt32(24)) & UInt32(0xFF)
        if alpha >= UInt32(128):
            oak_opaque += 1
        else:
            oak_trans += 1
    assert_true(oak_opaque > 1000 and oak_trans > 1000, "oak sprig atlas must have alpha cutout silhouette")

    var con_prof = oak_prof.copy()
    con_prof.foliage_style = SPECIES_FOLIAGE_CONIFER
    var con_atlas = _ecology_impostor_sprig_atlas(con_prof)
    assert_equal(con_atlas[1], 512)
    assert_equal(con_atlas[2], 512)
    assert_equal(len(con_atlas[0]), 512 * 512)

    var palm_prof = oak_prof.copy()
    palm_prof.foliage_style = SPECIES_FOLIAGE_PALM
    var palm_atlas = _ecology_impostor_sprig_atlas(palm_prof)
    assert_equal(palm_atlas[1], 512)
    assert_equal(palm_atlas[2], 512)
    assert_equal(len(palm_atlas[0]), 512 * 512)

    var bark_atlas = _ecology_impostor_bark_atlas()
    assert_equal(bark_atlas[1], 256)
    assert_equal(bark_atlas[2], 256)
    assert_equal(len(bark_atlas[0]), 256 * 256)

    var sp_cache = SpeciesAssetCache()
    var sp_idx = sp_cache.get_or_build("temperate", 0, 1, seed=42, grid_n=4, cell_res=16)
    ref sp_asset = sp_cache.assets[sp_idx]
    assert_equal(sp_asset.impostor_grid_n, 4)
    assert_equal(sp_asset.impostor_cell_res, 16)
    assert_equal(len(sp_asset.impostor_rgba), 64 * 64)
    var sp_nonzero = 0
    for px_i in range(len(sp_asset.impostor_rgba)):
        if (sp_asset.impostor_rgba[px_i] & UInt32(0xFF000000)) != UInt32(0):
            sp_nonzero += 1
    assert_true(sp_nonzero > 0, "baked species impostor atlas must have non-empty covered texels")

    # 2. #025 Stage3DSketchHost standard plugin roots trust policy (`add_standard_plugin_roots`)
    var ws_root = "/tmp/flint_v19f_trust_" + String(external_call["getpid", Int32]())
    _ = make_dirs(ws_root + "/build")
    _ = make_dirs(ws_root + "/plugins")
    var dummy_so = List[UInt8](length=4, fill=UInt8(0x7F))
    var ok_build_so = ws_root + "/build/sketch_guest.so"
    var ok_plug_so = ws_root + "/plugins/demo.so"
    var bad_root_so = ws_root + "/untrusted.so"
    assert_true(write_bytes(ok_build_so, dummy_so))
    assert_true(write_bytes(ok_plug_so, dummy_so))
    assert_true(write_bytes(bad_root_so, dummy_so))

    var pol = _stage3d_sketch_host_trust_policy(ws_root)
    assert_true(pol.is_enforced(), "Stage3D sketch host trust policy must enforce standard plugin roots")
    assert_true(pol.verify_source_path(ok_build_so)[0], "build/ plugin root must be allowed")
    assert_true(pol.verify_source_path(ok_plug_so)[0], "plugins/ root must be allowed")
    assert_false(pol.verify_source_path(bad_root_so)[0], "unscoped workspace root plugin must be rejected")
    assert_false(pol.verify_source_path("/tmp/untrusted.so")[0], "/tmp plugin outside standard roots must be rejected")
    _ = remove_file(ok_build_so)
    _ = remove_file(ok_plug_so)
    _ = remove_file(bad_root_so)

    var stage = Stage3D(width=64, height=64, headless=True, tier=0)
    var tp_opt = stage.app.resources.get_ptr[HotReloadTrustPolicyResource]()
    assert_true(Bool(tp_opt), "Stage3D must install scoped HotReloadTrustPolicyResource")
    ref stage_pol = tp_opt.value()[unsafe_offset=0].policy
    assert_true(stage_pol.is_enforced())
    assert_true(len(stage_pol.trusted_roots) >= 5, "Stage3D must register standard plugin roots")
    var has_build_root = False
    var has_plugins_root = False
    for ri in range(len(stage_pol.trusted_roots)):
        assert_true(stage_pol.trusted_roots[ri] != ".", "Stage3D must NEVER widen trust to raw '.'")
        if stage_pol.trusted_roots[ri] == "build":
            has_build_root = True
        elif stage_pol.trusted_roots[ri] == "plugins":
            has_plugins_root = True
    assert_true(has_build_root and has_plugins_root)
    assert_false(stage_pol.verify_source_path("/tmp/untrusted.so")[0])
    stage.app.shutdown()


def main() raises:
    test_wgs84_enu_and_gis_parsers()
    test_2559_building_scale_and_twilight_facades()
    test_drone_spline_sunset_clouds_and_waterfront_render()
    test_urban_block_clean_atlases_and_3dtiles_web_picking()
    test_v12f_batchid_web_pick_unoccluded_emissive_cdlod_and_impostors()
    test_v13f_shared_cdlod_shader_ecology_8x8_tint_and_http_tls_206()
    test_v14f_terrain_eviction_morph_and_clipped_windowboxes()
    test_v16f_terrain_diagonal_zero_ecology_leak_and_guest_bridge()
    test_v17f_block_lod_diagonal_shade_tint_zero_clone_and_scatter_biome()
    test_v19f_ecology_impostor_sprig_atlas_and_stage_trust_roots()
    print("[PASS] test_flint_v5_city_world (10/10 tests)")
