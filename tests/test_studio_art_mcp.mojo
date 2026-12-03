"""Regression Test Suite for M4B Zero-Compile Art MCP v2 Tools & `render.capture_viewport` (`tests/test_studio_art_mcp.mojo`)."""

from std.collections import List
from std.ffi import external_call
from std.math import abs, asin, atan2, isfinite
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import decode_png
from flint.assets.json import parse_json
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.devtools.mcp_v2 import (
    MCP_GATE_AUTO,
    MCP_GATE_MUTATING,
    McpServerV2,
    mcp_tool_is_mutating,
)
from flint.ecs import World
from flint.platform.os import file_size, get_time, make_dirs, read_bytes, remove_file, write_bytes
from flint.render.flip import flip_error_map, flip_mean
from flint.render.material_graph import BINDLESS_SLOT_NONE
from flint.render.plugin import (
    MaterialOverrideComponent,
    MeshRendererComponent,
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.scene import Scene
from flint.studio import FlintStudioState


def _make_tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var ns = Int(get_time() * 1000000.0)
    var path = "/tmp/flint_art_mcp_" + tag + "_" + String(pid) + "_" + String(ns)
    _ = make_dirs(path)
    return path


def _mcp_init(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) raises:
    var resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test_studio_art_mcp","version":"1.0"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(resp.find('"protocolVersion":"2025-06-18"') >= 0, "initialize failed: " + resp)


def _mcp_call(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
    req_id: Int,
    tool_name: String,
    args_json: String,
) raises -> String:
    var req = (
        '{"jsonrpc":"2.0","id":'
        + String(req_id)
        + ',"method":"tools/call","params":{"name":"'
        + tool_name
        + '","arguments":'
        + args_json
        + "}}"
    )
    return mcp.handle_jsonrpc(req, studio, assets, pool)


def _extract_result_ok(resp: String) -> Bool:
    return resp.find('"isError":false') >= 0 and resp.find('"ok":true') >= 0


def _assert_png_nonempty_and_dims(path: String, exp_w: Int, exp_h: Int) raises:
    assert_true(file_size(path) > 32, "PNG too small or missing: " + path)
    var bytes = read_bytes(path)
    assert_true(len(bytes) > 32, "failed to read PNG bytes: " + path)
    var dec = decode_png(bytes, 4096)
    assert_true(dec.valid, "decode_png failed for " + path)
    assert_equal(dec.width, exp_w)
    assert_equal(dec.height, exp_h)


def test_art_mcp_tools_registered_and_mutating() raises:
    var ws = _make_tmp_dir("reg")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    var list_resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
        studio,
        assets,
        pool,
    )
    var expected = List[String]()
    expected.append("scene.set_mood")
    expected.append("render.set_atmosphere")
    expected.append("procedural.create_mesh")
    expected.append("material.create_procedural")
    expected.append("light.spawn")
    expected.append("camera.set_view")
    expected.append("scene.batch_apply")
    for i in range(len(expected)):
        var name = expected[i]
        assert_true(list_resp.find('"' + name + '"') >= 0, "missing tool in tools/list: " + name)
        assert_true(mcp_tool_is_mutating(name), "expected mutating=True for " + name)
    assert_true(list_resp.find('"outputSchema"') >= 0, "2025-06-18 must expose outputSchema")


def test_mood_atmosphere_aliases_and_errors() raises:
    var ws = _make_tmp_dir("mood")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    # Test mood aliases: mood / preset / name across all 6 canonical presets.
    var r1 = _mcp_call(mcp, studio, assets, pool, 10, "scene.set_mood", '{"mood":"neon_rain"}')
    assert_true(_extract_result_ok(r1), "neon_rain failed: " + r1)
    assert_true(studio.art_env.has_override)
    assert_true(studio.art_env.rain_intensity > Float32(0.5))

    var r2 = _mcp_call(mcp, studio, assets, pool, 11, "scene.set_mood", '{"preset":"golden_hour"}')
    assert_true(_extract_result_ok(r2), "golden_hour preset alias failed: " + r2)
    assert_true(studio.art_env.exposure > Float32(1.0))

    var r3 = _mcp_call(mcp, studio, assets, pool, 12, "scene.set_mood", '{"name":"moonlit_fog"}')
    assert_true(_extract_result_ok(r3), "moonlit_fog name alias failed: " + r3)
    assert_true(studio.art_env.fog_density > Float32(0.01))

    for idx_m in range(3):
        var p = "overcast_studio"
        if idx_m == 1:
            p = "stylized_meadow"
        elif idx_m == 2:
            p = "void_gallery"
        var rm = _mcp_call(mcp, studio, assets, pool, 20 + idx_m, "scene.set_mood", '{"mood":"' + p + '"}')
        assert_true(_extract_result_ok(rm), "preset failed: " + p + " -> " + rm)

    # scene.set_mood must apply art_env without spawning surprise extra entities.
    assert_true(studio.art_env.has_override)
    assert_equal(studio.art_env.mood_name, "void_gallery")
    assert_equal(studio.live_entity_count(), 0)

    # Invalid mood must fail cleanly without changing current mood.
    var prev_mood = studio.art_env.mood_name
    var bad_m = _mcp_call(mcp, studio, assets, pool, 30, "scene.set_mood", '{"mood":"not_a_real_mood"}')
    assert_true(bad_m.find('"isError":true') >= 0, "invalid mood must return isError:true: " + bad_m)
    assert_equal(studio.art_env.mood_name, prev_mood)

    # render.set_atmosphere parameters + validation error handling.
    var atmo_ok = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        31,
        "render.set_atmosphere",
        '{"sun_elevation_deg":28,"sun_azimuth_deg":42,"exposure":1.35,"fog_density":0.025,"rain_intensity":0.4,"wetness":0.6,"bloom_intensity":0.22,"ambient_intensity":0.95}',
    )
    assert_true(_extract_result_ok(atmo_ok), "set_atmosphere failed: " + atmo_ok)
    assert_true(abs(studio.art_env.exposure - Float32(1.35)) < Float32(1e-4))
    assert_true(abs(studio.art_env.fog_density - Float32(0.025)) < Float32(1e-4))
    assert_true(abs(studio.art_env.weather_wetness - Float32(0.6)) < Float32(1e-4))

    var atmo_bad = _mcp_call(mcp, studio, assets, pool, 32, "render.set_atmosphere", '{"exposure":-0.5}')
    assert_true(atmo_bad.find('"isError":true') >= 0, "negative exposure must error: " + atmo_bad)
    assert_true(abs(studio.art_env.exposure - Float32(1.35)) < Float32(1e-4), "failed set_atmosphere mutated exposure")


def test_procedural_mesh_material_override_and_bindless_slots() raises:
    var ws = _make_tmp_dir("meshmat")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    # Spawn a procedural material first (`pattern`/`preset`/`kind` + `color`/`base_color`).
    var m_stone = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        10,
        "material.create_procedural",
        '{"name":"stone_wall","pattern":"weathered_stone","base_color":[0.48,0.46,0.44],"roughness":0.85}',
    )
    assert_true(_extract_result_ok(m_stone), "weathered_stone failed: " + m_stone)

    var m_glass = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        11,
        "material.create_procedural",
        '{"name":"frosted_pane","preset":"frosted_glass","color":[0.72,0.88,0.98],"opacity":0.32}',
    )
    assert_true(_extract_result_ok(m_glass), "frosted_glass failed: " + m_glass)

    var m_glow = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        12,
        "material.create_procedural",
        '{"name":"neon_sign","kind":"emissive","color":[0.15,0.92,0.85],"emissive":[0.2,4.0,3.8]}',
    )
    assert_true(_extract_result_ok(m_glow), "emissive failed: " + m_glow)

    # Invalid preset / empty name must fail cleanly.
    var m_bad = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        13,
        "material.create_procedural",
        '{"name":"bad_mat","preset":"nonexistent_preset_xyz"}',
    )
    assert_true(m_bad.find('"isError":true') >= 0, "unknown material preset must fail: " + m_bad)

    # Create procedural meshes using shape / primitive / kind / type aliases + physics + named material.
    var count0 = studio.live_entity_count()
    var pm1 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        20,
        "procedural.create_mesh",
        '{"name":"StoneBlock","shape":"box","size":[2.0,1.5,1.0],"position":[0,1,0],"material":"stone_wall","physics":"static"}',
    )
    assert_true(_extract_result_ok(pm1), "box mesh failed: " + pm1)
    assert_equal(studio.live_entity_count(), count0 + 1)

    var pm2 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        21,
        "procedural.create_mesh",
        '{"name":"GlassOrb","primitive":"sphere","radius":0.75,"position":[2,1,0],"material":"frosted_pane"}',
    )
    assert_true(_extract_result_ok(pm2), "sphere mesh failed: " + pm2)

    var pm3 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        22,
        "procedural.create_mesh",
        '{"name":"TintedTorus","kind":"torus","radius":0.8,"minor_radius":0.25,"position":[-2,1,0],"base_color":[0.9,0.2,0.2]}',
    )
    assert_true(_extract_result_ok(pm3), "torus mesh failed: " + pm3)

    # Invalid shape / negative size must fail without spawning.
    var cnt_before_err = studio.live_entity_count()
    var pm_bad = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        23,
        "procedural.create_mesh",
        '{"name":"BadMesh","shape":"hypercube_99d"}',
    )
    assert_true(pm_bad.find('"isError":true') >= 0, "invalid shape must fail: " + pm_bad)
    assert_equal(studio.live_entity_count(), cnt_before_err)

    var pm_neg = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        24,
        "procedural.create_mesh",
        '{"name":"NegMesh","shape":"sphere","radius":-1.0}',
    )
    assert_true(pm_neg.find('"isError":true') >= 0, "negative radius must fail: " + pm_neg)
    assert_equal(studio.live_entity_count(), cnt_before_err)

    # Verify MaterialOverrideComponent.enabled == False on procedural meshes so
    # `build_overridden_material` preserves procedural / glass / cel / emissive materials.
    var saw_stone_mo = False
    var saw_glass_mo = False
    var saw_tinted_mo = False
    var tinted_eid = -1
    for e_idx in range(len(studio.entities)):
        if not studio.is_alive_id(e_idx):
            continue
        var e = studio.resolve_entity(e_idx)
        var nm = studio.entities[e_idx].name
        if nm == "StoneBlock":
            var mo = studio.app.world.get_ptr[MaterialOverrideComponent](e)
            assert_true(Bool(mo), "StoneBlock missing MaterialOverrideComponent")
            assert_false(mo.value()[].enabled, "StoneBlock named material must keep MaterialOverrideComponent.enabled=False")
            assert_true(Bool(studio.app.world.get_ptr[MeshRendererComponent](e)))
            saw_stone_mo = True
        elif nm == "GlassOrb":
            var mo = studio.app.world.get_ptr[MaterialOverrideComponent](e)
            assert_true(Bool(mo), "GlassOrb missing MaterialOverrideComponent")
            assert_false(mo.value()[].enabled, "GlassOrb named glass material must keep MaterialOverrideComponent.enabled=False")
            saw_glass_mo = True
        elif nm == "TintedTorus":
            var mo = studio.app.world.get_ptr[MaterialOverrideComponent](e)
            assert_true(Bool(mo), "TintedTorus missing MaterialOverrideComponent")
            assert_false(mo.value()[].enabled, "TintedTorus baked material must keep MaterialOverrideComponent.enabled=False")
            assert_true(mo.value()[].base_color.x > Float32(0.8))
            tinted_eid = e_idx
            saw_tinted_mo = True
    assert_true(saw_stone_mo and saw_glass_mo and saw_tinted_mo and tinted_eid >= 0, "did not observe all procedural entities")

    # Assign emissive material to TintedTorus by entity_id -> enabled remains False!
    var assign_r = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        25,
        "material.create_procedural",
        '{"name":"neon_sign_2","preset":"emissive","entity_id":' + String(tinted_eid) + ',"color":[0.2,1.0,0.4]}',
    )
    assert_true(_extract_result_ok(assign_r), "material entity_id assign failed: " + assign_r)
    for e_idx in range(len(studio.entities)):
        if not studio.is_alive_id(e_idx):
            continue
        if studio.entities[e_idx].name == "TintedTorus":
            var e = studio.resolve_entity(e_idx)
            var mo = studio.app.world.get_ptr[MaterialOverrideComponent](e)
            assert_false(mo.value()[].enabled, "assigning procedural material must keep enabled=False")

    # Stress-test < 255 bindless slot safety by creating > 90 textured procedural materials.
    for bi in range(95):
        var mat_name = "slot_stress_" + String(bi)
        var br = _mcp_call(
            mcp,
            studio,
            assets,
            pool,
            100 + bi,
            "material.create_procedural",
            '{"name":"' + mat_name + '","pattern":"wood","tex_size":32,"seed":' + String(bi + 1) + "}",
        )
        assert_true(_extract_result_ok(br), "bindless slot stress failed at " + String(bi) + ": " + br)
    assert_true(len(studio.proc_materials) >= 98)
    for item in studio.proc_materials.items():
        var a_slot = Int(item.value.stage_mat.asset.albedo_slot)
        var n_slot = Int(item.value.stage_mat.asset.normal_slot)
        var o_slot = Int(item.value.stage_mat.asset.orm_slot)
        assert_true(
            item.value.stage_mat.asset.albedo_slot == BINDLESS_SLOT_NONE or a_slot < 255,
            "bindless albedo_slot >= 255",
        )
        assert_true(
            item.value.stage_mat.asset.normal_slot == BINDLESS_SLOT_NONE or n_slot < 255,
            "bindless normal_slot >= 255",
        )
        assert_true(
            item.value.stage_mat.asset.orm_slot == BINDLESS_SLOT_NONE or o_slot < 255,
            "bindless orm_slot >= 255",
        )


def test_light_spawn_camera_set_view_and_errors() raises:
    var ws = _make_tmp_dir("lightcam")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    var lp = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        10,
        "light.spawn",
        '{"name":"WarmKey","kind":"point","position":[3,4,-2],"color":[1.0,0.8,0.5],"intensity":6.5,"radius":14.0}',
    )
    assert_true(_extract_result_ok(lp), "point light failed: " + lp)

    var ls = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        11,
        "light.spawn",
        '{"name":"StageSpot","light_type":"spot","pos":[-3,5,4],"target":[0,1,0],"intensity":9.0,"radius":18.0,"cone_angle":35.0}',
    )
    assert_true(_extract_result_ok(ls), "spot light failed: " + ls)

    var lsun = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        12,
        "light.spawn",
        '{"name":"RimSun","type":"sun","direction":[0.3,-0.8,0.4],"intensity":3.0}',
    )
    assert_true(_extract_result_ok(lsun), "sun light failed: " + lsun)

    var saw_pt = False
    var saw_sp = False
    for e_idx in range(len(studio.entities)):
        if not studio.is_alive_id(e_idx):
            continue
        var e = studio.resolve_entity(e_idx)
        if studio.app.world.has[PointLightComponent](e):
            saw_pt = True
        if studio.app.world.has[SpotLightComponent](e):
            saw_sp = True
    assert_true(saw_pt and saw_sp, "expected PointLightComponent & SpotLightComponent in ECS")

    var cnt_before_bad_light = studio.live_entity_count()
    var lbad = _mcp_call(mcp, studio, assets, pool, 13, "light.spawn", '{"kind":"laser_beam","intensity":-1.0}')
    assert_true(lbad.find('"isError":true') >= 0, "bad light must error: " + lbad)
    assert_equal(studio.live_entity_count(), cnt_before_bad_light)

    # camera.set_view aliases: eye / position / pos and target / look_at / center.
    var cam1 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        20,
        "camera.set_view",
        '{"eye":[5.0,3.5,8.0],"target":[0.0,1.0,0.0],"fov":52.0}',
    )
    assert_true(_extract_result_ok(cam1), "camera.set_view eye/target failed: " + cam1)
    assert_true(abs(studio.fov_y_deg - Float32(52.0)) < Float32(1e-3))

    var cam2 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        21,
        "camera.set_view",
        '{"position":[-6.0,4.0,7.0],"look_at":[1.0,0.5,0.0],"fov_deg":44.0}',
    )
    assert_true(_extract_result_ok(cam2), "camera.set_view position/look_at failed: " + cam2)
    assert_true(abs(studio.fov_y_deg - Float32(44.0)) < Float32(1e-3))

    var cam_bad = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        22,
        "camera.set_view",
        '{"eye":[1,2,3],"target":[1,2,3]}',
    )
    assert_true(cam_bad.find('"isError":true') >= 0, "degenerate eye==target must error: " + cam_bad)
    assert_true(abs(studio.fov_y_deg - Float32(44.0)) < Float32(1e-3))


def test_batch_apply_atomic_rollback_undo_and_single_gate() raises:
    var ws = _make_tmp_dir("batch")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    var base_hash = studio.state_hash()
    var base_cnt = studio.live_entity_count()
    var base_fov = studio.fov_y_deg
    var base_mood = studio.art_env.mood_name

    # 1. Failing batch mid-way must roll back ALL prior ops & leave undo_depth=0.
    var bad_batch = '{"ops":[{"tool":"scene.set_mood","arguments":{"mood":"neon_rain"}},{"tool":"procedural.create_mesh","arguments":{"name":"RollbackBox","shape":"box"}},{"tool":"camera.set_view","arguments":{"eye":[1,1,1],"target":[1,1,1]}},{"tool":"light.spawn","arguments":{"kind":"point"}}]}'
    var bad_resp = _mcp_call(mcp, studio, assets, pool, 10, "scene.batch_apply", bad_batch)
    assert_true(bad_resp.find('"isError":true') >= 0, "mid-failing batch must return isError:true: " + bad_resp)
    assert_equal(studio.live_entity_count(), base_cnt)
    assert_equal(studio.state_hash(), base_hash)
    assert_equal(studio.art_env.mood_name, base_mood)
    assert_true(abs(studio.fov_y_deg - base_fov) < Float32(1e-4))
    assert_equal(len(studio.undo_stack), 0)

    # 2. Successful multi-op batch under MCP_GATE_MUTATING requires ONLY 1 gate approval,
    # creates 1 undo transaction, and 1-step undo reverts entities + mood + camera.
    mcp.set_gate_mode(MCP_GATE_MUTATING)
    _ = mcp.take_tool_events()

    var good_args = '{"actions":[{"tool":"scene.set_mood","arguments":{"mood":"golden_hour"}},{"tool":"material.create_procedural","arguments":{"name":"BatchGold","pattern":"brushed_metal","color":[0.95,0.75,0.35]}},{"tool":"procedural.create_mesh","arguments":{"name":"BatchSculpt","shape":"torus_knot","position":[0,1.2,0],"material":"BatchGold"}},{"tool":"light.spawn","arguments":{"name":"BatchKey","kind":"point","position":[3,4,4],"intensity":8.0}},{"tool":"camera.set_view","arguments":{"eye":[4,3,6],"target":[0,1,0],"fov":48.0}}]}'
    var blocked = _mcp_call(mcp, studio, assets, pool, 11, "scene.batch_apply", good_args)
    assert_true(blocked.find("approval_required") >= 0, "batch must be gated once: " + blocked)
    assert_equal(studio.live_entity_count(), base_cnt)
    var evs1 = mcp.take_tool_events()
    assert_equal(len(evs1), 1)
    assert_true(evs1[0].blocked_by_gate)

    mcp.allow_tool_once("scene.batch_apply", good_args)
    var approved = _mcp_call(mcp, studio, assets, pool, 12, "scene.batch_apply", good_args)
    assert_true(_extract_result_ok(approved), "approved batch failed: " + approved)
    var evs2 = mcp.take_tool_events()
    assert_equal(len(evs2), 1)
    assert_false(evs2[0].blocked_by_gate)

    assert_equal(studio.live_entity_count(), base_cnt + 2)
    assert_equal(studio.art_env.mood_name, "golden_hour")
    assert_true(abs(studio.fov_y_deg - Float32(48.0)) < Float32(1e-3))
    assert_equal(len(studio.undo_stack), 1)
    var post_batch_hash = studio.state_hash()
    assert_true(post_batch_hash != base_hash)

    # 1-step undo via studio.undo_redo reverts EVERYTHING (entities + mood + camera)!
    mcp.set_gate_mode(MCP_GATE_AUTO)
    var undo_r = _mcp_call(mcp, studio, assets, pool, 13, "studio.undo_redo", '{"action":"undo"}')
    assert_true(_extract_result_ok(undo_r), "undo failed: " + undo_r)
    assert_equal(studio.live_entity_count(), base_cnt)
    assert_equal(studio.art_env.mood_name, base_mood)
    assert_true(abs(studio.fov_y_deg - base_fov) < Float32(1e-3))
    assert_equal(len(studio.undo_stack), 0)
    assert_equal(len(studio.redo_stack), 1)

    # 1-step redo restores everything cleanly!
    var redo_r = _mcp_call(mcp, studio, assets, pool, 14, "studio.undo_redo", '{"action":"redo"}')
    assert_true(_extract_result_ok(redo_r), "redo failed: " + redo_r)
    assert_equal(studio.live_entity_count(), base_cnt + 2)
    assert_equal(studio.art_env.mood_name, "golden_hour")
    assert_true(abs(studio.fov_y_deg - Float32(48.0)) < Float32(1e-3))


def test_capture_viewport_pixel_diffs_and_clamp() raises:
    var ws = _make_tmp_dir("cap")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    var p0 = ws + "/cap_0.png"
    var p0_rep = ws + "/cap_0_rep.png"
    var p1 = ws + "/cap_1.png"
    var p2 = ws + "/cap_2_clamp.png"

    var c0 = _mcp_call(mcp, studio, assets, pool, 10, "render.capture_viewport", '{"output_path":"' + p0 + '","width":160,"height":120}')
    assert_true(_extract_result_ok(c0), "cap_0 failed: " + c0)
    _assert_png_nonempty_and_dims(p0, 160, 120)

    # Repeat capture with reference_path must show flip_mean == 0.0.
    var c0_rep = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        11,
        "render.capture_viewport",
        '{"output_path":"' + p0_rep + '","width":160,"height":120,"reference_path":"' + p0 + '"}',
    )
    assert_true(_extract_result_ok(c0_rep), "cap_0_rep failed: " + c0_rep)
    assert_true(c0_rep.find('"has_flip_diff":true') >= 0)
    var dec0 = decode_png(read_bytes(p0))
    var dec0_rep = decode_png(read_bytes(p0_rep))
    var self_flip = flip_mean(flip_error_map(dec0.pixels, dec0_rep.pixels, 160, 120))
    assert_true(self_flip < Float64(1e-5), "repeat capture flip_mean must be ~0, got " + String(self_flip))

    # Mutate scene via mood + bright procedural mesh + light + camera -> capture must differ visibly!
    var b = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        12,
        "scene.batch_apply",
        '{"ops":[{"tool":"scene.set_mood","arguments":{"mood":"neon_rain"}},{"tool":"procedural.create_mesh","arguments":{"name":"BrightSphere","shape":"sphere","radius":1.8,"position":[0,1.2,0],"base_color":[0.98,0.3,0.15]}},{"tool":"light.spawn","arguments":{"name":"Key","kind":"point","position":[2,3,4],"intensity":12.0}},{"tool":"camera.set_view","arguments":{"eye":[0,2,5],"target":[0,1.2,0]}}]}',
    )
    assert_true(_extract_result_ok(b), "batch before cap_1 failed: " + b)
    var c1 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        13,
        "render.capture_viewport",
        '{"output_path":"' + p1 + '","width":160,"height":120,"reference_path":"' + p0 + '"}',
    )
    assert_true(_extract_result_ok(c1), "cap_1 failed: " + c1)
    _assert_png_nonempty_and_dims(p1, 160, 120)
    var dec1 = decode_png(read_bytes(p1))
    var diff_flip = flip_mean(flip_error_map(dec0.pixels, dec1.pixels, 160, 120))
    assert_true(diff_flip > Float64(0.01), "scene change must alter rendered viewport pixels, got flip=" + String(diff_flip))

    # Extreme dimensions clamped to [64, 2048].
    var c2 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        14,
        "render.capture_viewport",
        '{"output_path":"' + p2 + '","width":99999,"height":99999}',
    )
    assert_true(_extract_result_ok(c2), "cap_2_clamp failed: " + c2)
    _assert_png_nonempty_and_dims(p2, 2048, 2048)

    _ = remove_file(p0)
    _ = remove_file(p0_rep)
    _ = remove_file(p1)
    _ = remove_file(p2)


def test_scene_save_load_art_env_and_camera_roundtrip() raises:
    var ws = _make_tmp_dir("save_load_art")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    var batch_args = (
        '{"ops":['
        '{"tool":"scene.set_mood","arguments":{"mood":"golden_hour"}},'
        '{"tool":"render.set_atmosphere","arguments":{"fog_density":0.015,"sun_elevation":28.0}},'
        '{"tool":"material.create_procedural","arguments":{"name":"RoundtripBronze","pattern":"brushed_metal","color":[0.85,0.62,0.32]}},'
        '{"tool":"procedural.create_mesh","arguments":{"name":"RoundtripPlinth","shape":"box","size":[2.0,0.6,2.0],"position":[0,0.3,0],"material":"RoundtripBronze"}},'
        '{"tool":"procedural.create_mesh","arguments":{"name":"RoundtripOrb","shape":"sphere","radius":0.7,"position":[0,1.4,0],"material":"RoundtripBronze"}},'
        '{"tool":"light.spawn","arguments":{"name":"RoundtripKey","kind":"point","position":[3.0,4.0,3.0],"intensity":10.0}},'
        '{"tool":"camera.set_view","arguments":{"eye":[4.2,2.8,5.4],"target":[0.0,1.0,0.0],"fov":46.0}}'
        ']}'
    )
    var b_resp = _mcp_call(mcp, studio, assets, pool, 10, "scene.batch_apply", batch_args)
    assert_true(_extract_result_ok(b_resp), "batch_apply failed: " + b_resp)

    var shot_init = ws + "/roundtrip_init.png"
    var c_init = _mcp_call(
        mcp, studio, assets, pool, 11, "render.capture_viewport",
        '{"output_path":"' + shot_init + '","width":160,"height":120}',
    )
    assert_true(_extract_result_ok(c_init), "capture init failed: " + c_init)
    _assert_png_nonempty_and_dims(shot_init, 160, 120)

    var cnt_init = studio.live_entity_count()
    var hash_init = studio.state_hash()
    var env_hash_init = studio.art_env.hash64()
    var cam_pos_init = studio.cam_pos
    var cam_tgt_init = studio.cam_target
    var fov_init = studio.fov_y_deg

    # Save to .flscn and verify JSON embeds art_env + art_camera with zero extra ECS entities.
    var scn_path = ws + "/art_roundtrip.flscn"
    var sv = _mcp_call(mcp, studio, assets, pool, 12, "scene.save", '{"path":"' + scn_path + '"}')
    assert_true(_extract_result_ok(sv), "scene.save failed: " + sv)
    var raw_scn = read_bytes(scn_path)
    var doc = parse_json(raw_scn)
    assert_true(doc.valid, "saved .flscn must be valid JSON")
    assert_true(doc.object_get(doc.root, "art_env") >= 0, "saved .flscn missing art_env")
    assert_true(doc.object_get(doc.root, "art_camera") >= 0, "saved .flscn missing art_camera")
    assert_equal(doc.array_size(doc.object_get(doc.root, "entities")), cnt_init)

    # Scene.load_flscn_bytes must ignore extra top-level keys cleanly.
    var probe_world = World()
    studio.registry.ensure_registered_in_world(probe_world)
    var probe_scene = Scene()
    assert_true(probe_scene.load_flscn_bytes(probe_world, studio.registry, raw_scn, clear_existing=True))

    # Mutate mood, atmosphere, camera, and despawn an entity.
    var mut_mood = _mcp_call(mcp, studio, assets, pool, 13, "scene.set_mood", '{"mood":"moonlit_fog"}')
    assert_true(_extract_result_ok(mut_mood), "mutate mood failed: " + mut_mood)
    var mut_cam = _mcp_call(
        mcp, studio, assets, pool, 14, "camera.set_view",
        '{"eye":[-5.0,6.0,-4.0],"target":[1.0,0.0,1.0],"fov":62.0}',
    )
    assert_true(_extract_result_ok(mut_cam), "mutate cam failed: " + mut_cam)
    var despawn_id = -1
    for i in range(len(studio.entities)):
        if studio.is_alive_id(i):
            despawn_id = i
            break
    assert_true(despawn_id >= 0)
    var desp = _mcp_call(mcp, studio, assets, pool, 15, "ecs.despawn_entity", '{"entity_id":' + String(despawn_id) + "}")
    assert_true(_extract_result_ok(desp), "despawn failed: " + desp)
    assert_equal(studio.live_entity_count(), cnt_init - 1)
    assert_equal(studio.art_env.mood_name, "moonlit_fog")

    # Reload via scene.load -> exact ECS count, state_hash, art_env, camera, and FLIP-matching render.
    var ld = _mcp_call(mcp, studio, assets, pool, 16, "scene.load", '{"path":"' + scn_path + '"}')
    assert_true(_extract_result_ok(ld), "scene.load failed: " + ld)
    assert_equal(studio.live_entity_count(), cnt_init)
    assert_equal(studio.state_hash(), hash_init)
    assert_equal(studio.art_env.hash64(), env_hash_init)
    assert_equal(studio.art_env.mood_name, "golden_hour")
    assert_true((studio.cam_pos - cam_pos_init).length() < Float32(1e-3))
    assert_true((studio.cam_target - cam_tgt_init).length() < Float32(1e-3))
    assert_true(abs(studio.fov_y_deg - fov_init) < Float32(1e-3))

    var shot_reload = ws + "/roundtrip_reload.png"
    var c_reload = _mcp_call(
        mcp, studio, assets, pool, 17, "render.capture_viewport",
        '{"output_path":"' + shot_reload + '","width":160,"height":120,"reference_path":"' + shot_init + '"}',
    )
    assert_true(_extract_result_ok(c_reload), "capture reload failed: " + c_reload)
    var dec_init = decode_png(read_bytes(shot_init))
    var dec_rel = decode_png(read_bytes(shot_reload))
    var flp = flip_mean(flip_error_map(dec_init.pixels, dec_rel.pixels, 160, 120))
    assert_true(flp < Float64(1e-4), "reloaded render must match initial shot, got flip=" + String(flp))

    # studio.undo_redo on the load restores moonlit_fog & mutated camera; redo restores golden_hour & saved camera.
    var u1 = _mcp_call(mcp, studio, assets, pool, 18, "studio.undo_redo", '{"action":"undo"}')
    assert_true(_extract_result_ok(u1), "undo load failed: " + u1)
    assert_equal(studio.live_entity_count(), cnt_init - 1)
    assert_equal(studio.art_env.mood_name, "moonlit_fog")
    assert_true(abs(studio.fov_y_deg - Float32(62.0)) < Float32(1e-3))

    var r1 = _mcp_call(mcp, studio, assets, pool, 19, "studio.undo_redo", '{"action":"redo"}')
    assert_true(_extract_result_ok(r1), "redo load failed: " + r1)
    assert_equal(studio.live_entity_count(), cnt_init)
    assert_equal(studio.art_env.hash64(), env_hash_init)
    assert_equal(studio.art_env.mood_name, "golden_hour")
    assert_true(abs(studio.fov_y_deg - fov_init) < Float32(1e-3))

    # Loading a legacy .flscn without art_env resets art_env.has_override to False.
    var legacy_path = ws + "/legacy_plain.flscn"
    var legacy_scn = Scene()
    var legacy_str = legacy_scn.save_flscn_string(studio.app.world, studio.registry)
    var legacy_bytes = List[UInt8](legacy_str.as_bytes())
    assert_true(write_bytes(legacy_path, legacy_bytes))
    var ld_leg = _mcp_call(mcp, studio, assets, pool, 20, "scene.load", '{"path":"' + legacy_path + '"}')
    assert_true(_extract_result_ok(ld_leg), "legacy load failed: " + ld_leg)
    assert_false(studio.art_env.has_override)
    assert_equal(studio.art_env.mood_name, "default")

    # Loading a .flscn with Float64-finite numbers that overflow Float32 (1e40 / -1e40) must remain finite & bounded.
    var overflow_path = ws + "/overflow_f32.flscn"
    var ov_close = legacy_str.rfind("}")
    assert_true(ov_close >= 0)
    var ov_before = String(legacy_str[byte=:ov_close]).rstrip(" \t\r\n")
    var ov_json = (
        ov_before
        + ',\n  "art_env": {"has_override": true, "mood_name": "overflow_test", '
        + '"exposure": 1e40, "turbidity": -1e40, "sun_dir": [1e40, 0.0, 0.0], '
        + '"sun_radiance": [1e40, -1e40, 1.0], "ibl_intensity": 1e40, "fog_density": -1e40}'
        + ',\n  "art_camera": {"eye": [1e40, 2.0, 3.0], "target": [0.0, 1.0, 0.0], "fov_deg": 1e40}\n}\n'
    )
    var ov_bytes = List[UInt8](ov_json.as_bytes())
    assert_true(write_bytes(overflow_path, ov_bytes))
    var ld_ov = _mcp_call(mcp, studio, assets, pool, 21, "scene.load", '{"path":"' + overflow_path + '"}')
    assert_true(_extract_result_ok(ld_ov), "overflow load failed: " + ld_ov)
    assert_true(studio.art_env.has_override)
    assert_true(isfinite(studio.art_env.exposure))
    assert_true(isfinite(studio.art_env.turbidity))
    assert_true(isfinite(studio.art_env.ibl_intensity))
    assert_true(isfinite(studio.art_env.fog_density))
    assert_true(isfinite(studio.art_env.sun_dir.x) and isfinite(studio.art_env.sun_dir.y) and isfinite(studio.art_env.sun_dir.z))
    assert_true(abs(studio.art_env.sun_dir.length() - Float32(1.0)) < Float32(1e-3))
    assert_true(isfinite(studio.art_env.sun_radiance.x) and isfinite(studio.art_env.sun_radiance.y) and isfinite(studio.art_env.sun_radiance.z))
    assert_true(isfinite(studio.art_env.solar_intensity) and isfinite(studio.art_env.aerial_km_per_unit))
    assert_true(isfinite(studio.art_env.cloud_coverage) and isfinite(studio.art_env.star_intensity))
    assert_true(isfinite(studio.art_env.bloom_intensity) and isfinite(studio.art_env.bloom_threshold))
    assert_true(isfinite(studio.art_env.grade_saturation) and isfinite(studio.art_env.grade_contrast))
    assert_true(isfinite(studio.art_env.vignette_strength) and isfinite(studio.art_env.sun_shadow_softness))
    assert_true(isfinite(studio.cam_pos.x) and isfinite(studio.cam_pos.y) and isfinite(studio.cam_pos.z))
    assert_true(isfinite(studio.cam_target.x) and isfinite(studio.cam_target.y) and isfinite(studio.cam_target.z))
    assert_true(isfinite(studio.fov_y_deg))
    assert_true(studio.fov_y_deg >= Float32(10.0) and studio.fov_y_deg <= Float32(150.0))

    _ = remove_file(shot_init)
    _ = remove_file(shot_reload)
    _ = remove_file(scn_path)
    _ = remove_file(legacy_path)
    _ = remove_file(overflow_path)


def test_set_atmosphere_and_param_aliases_adversarial() raises:
    var ws = _make_tmp_dir("adv")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    # C2-G1: sun_azimuth_deg alias + single-axis elevation/azimuth preservation + bloom/ambient aliases
    var r1 = _mcp_call(
        mcp, studio, assets, pool, 10, "render.set_atmosphere",
        '{"sun_azimuth_deg":120.0,"sun_elevation_deg":30.0,"bloom_intensity":0.33,"ambient_intensity":0.85}',
    )
    assert_true(_extract_result_ok(r1), "set_atmosphere failed: " + r1)
    var az1 = atan2(studio.art_env.sun_dir.z, studio.art_env.sun_dir.x) * Float32(57.2957795)
    var el1 = asin(studio.art_env.sun_dir.y) * Float32(57.2957795)
    assert_true(abs(az1 - Float32(120.0)) < Float32(1.0), "sun_azimuth_deg=120 ignored, got " + String(az1))
    assert_true(abs(el1 - Float32(30.0)) < Float32(1.0), "sun_elevation_deg=30 mismatch, got " + String(el1))
    assert_true(abs(studio.art_env.bloom_intensity - Float32(0.33)) < Float32(1e-4))
    assert_true(abs(studio.art_env.ibl_intensity - Float32(0.85)) < Float32(1e-4))

    # Updating ONLY sun_elevation must preserve azimuth=120
    var r2 = _mcp_call(mcp, studio, assets, pool, 11, "render.set_atmosphere", '{"sun_elevation":15.0}')
    assert_true(_extract_result_ok(r2))
    var az2 = atan2(studio.art_env.sun_dir.z, studio.art_env.sun_dir.x) * Float32(57.2957795)
    var el2 = asin(studio.art_env.sun_dir.y) * Float32(57.2957795)
    assert_true(abs(az2 - Float32(120.0)) < Float32(1.0), "elevation-only update clobbered azimuth to " + String(az2))
    assert_true(abs(el2 - Float32(15.0)) < Float32(1.0), "elevation not updated to 15, got " + String(el2))

    # Updating ONLY sun_azimuth must preserve elevation=15
    var r3 = _mcp_call(mcp, studio, assets, pool, 12, "render.set_atmosphere", '{"sun_azimuth":150.0}')
    assert_true(_extract_result_ok(r3))
    var az3 = atan2(studio.art_env.sun_dir.z, studio.art_env.sun_dir.x) * Float32(57.2957795)
    var el3 = asin(studio.art_env.sun_dir.y) * Float32(57.2957795)
    assert_true(abs(az3 - Float32(150.0)) < Float32(1.0), "azimuth not updated to 150, got " + String(az3))
    assert_true(abs(el3 - Float32(15.0)) < Float32(1.0), "azimuth-only update warped elevation to " + String(el3))

    # Negative bloom_intensity / ambient_intensity must fail cleanly
    var bad_blm = _mcp_call(mcp, studio, assets, pool, 13, "render.set_atmosphere", '{"bloom_intensity":-0.2}')
    assert_true(bad_blm.find('"isError":true') >= 0)
    assert_true(abs(studio.art_env.bloom_intensity - Float32(0.33)) < Float32(1e-4))
    var bad_amb = _mcp_call(mcp, studio, assets, pool, 14, "render.set_atmosphere", '{"ambient_intensity":-0.5}')
    assert_true(bad_amb.find('"isError":true') >= 0)
    assert_true(abs(studio.art_env.ibl_intensity - Float32(0.85)) < Float32(1e-4))

    # C2-G2: material.create_procedural opacity & emissive Vec3 + light.spawn cone_angle
    var g1 = _mcp_call(mcp, studio, assets, pool, 20, "material.create_procedural", '{"name":"GlassOp","preset":"glass","opacity":0.85}')
    assert_true(_extract_result_ok(g1))
    var g1_val = studio.proc_materials.get("GlassOp").value().copy()
    assert_true(abs(g1_val.stage_mat.glass_params.opacity - Float32(0.85)) < Float32(0.01), "glass opacity=0.85 ignored")

    var g2 = _mcp_call(mcp, studio, assets, pool, 21, "material.create_procedural", '{"name":"FrostedOp","preset":"frosted_glass","opacity":0.32}')
    assert_true(_extract_result_ok(g2))
    var g2_val = studio.proc_materials.get("FrostedOp").value().copy()
    assert_true(abs(g2_val.stage_mat.glass_params.opacity - Float32(0.32)) < Float32(0.01), "frosted_glass opacity=0.32 ignored")

    var em_r = _mcp_call(mcp, studio, assets, pool, 22, "material.create_procedural", '{"name":"EmVec","preset":"emissive","color":[1,1,1],"emissive":[0.2,4.0,3.8]}')
    assert_true(_extract_result_ok(em_r))
    var em_val = studio.proc_materials.get("EmVec").value().stage_mat.asset.emissive
    assert_true(abs(em_val.x - Float32(0.2)) < Float32(0.05) and abs(em_val.y - Float32(4.0)) < Float32(0.05) and abs(em_val.z - Float32(3.8)) < Float32(0.05))

    var sp1 = _mcp_call(mcp, studio, assets, pool, 30, "light.spawn", '{"name":"SpotCone50","kind":"spot","pos":[0,4,0],"target":[0,0,0],"cone_angle":50.0}')
    assert_true(_extract_result_ok(sp1))
    var sp2 = _mcp_call(mcp, studio, assets, pool, 31, "light.spawn", '{"name":"SpotCone12","kind":"spot","pos":[0,4,0],"target":[0,0,0],"cone_angle":12.0}')
    assert_true(_extract_result_ok(sp2))
    var saw_50 = False
    var saw_12 = False
    for e_idx in range(len(studio.entities)):
        if not studio.is_alive_id(e_idx):
            continue
        var e = studio.resolve_entity(e_idx)
        var sc_opt = studio.app.world.get_ptr[SpotLightComponent](e)
        if sc_opt:
            var sc = sc_opt.value()[]
            if abs(sc.outer_deg - Float32(50.0)) < Float32(0.1):
                assert_true(sc.inner_deg <= sc.outer_deg)
                saw_50 = True
            if abs(sc.outer_deg - Float32(12.0)) < Float32(0.1):
                assert_true(sc.inner_deg <= sc.outer_deg)
                saw_12 = True
    assert_true(saw_50 and saw_12, "SpotLightComponent cone_angle 50 and 12 must be applied with inner_deg <= outer_deg")


def test_create_procedural_pbr_and_atmosphere_edge_guards() raises:
    var ws = _make_tmp_dir("pbr_atmo_adv")
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=ws)
    _mcp_init(mcp, studio, assets, pool)

    # P45-G1: material.create_procedural preset="pbr" must preserve metallic, clearcoat, opacity, and PBR specular_factor=1.0
    var r_pbr = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        1,
        "material.create_procedural",
        '{"name":"RawChrome","preset":"pbr","color":[0.92,0.92,0.94],"roughness":0.12,"metallic":1.0,"clearcoat":0.8,"opacity":0.5}',
    )
    assert_true(_extract_result_ok(r_pbr), "preset=pbr failed: " + r_pbr)
    var mat = studio.proc_materials.get("RawChrome").value().stage_mat.asset.copy()
    assert_true(abs(mat.metallic - Float32(1.0)) < Float32(1e-4), "preset=pbr dropped metallic: got " + String(mat.metallic))
    assert_true(abs(mat.roughness - Float32(0.12)) < Float32(1e-4), "preset=pbr roughness mismatch: got " + String(mat.roughness))
    assert_true(abs(mat.clearcoat - Float32(0.8)) < Float32(1e-4), "preset=pbr dropped clearcoat: got " + String(mat.clearcoat))
    assert_true(abs(mat.opacity - Float32(0.5)) < Float32(1e-4), "preset=pbr dropped opacity: got " + String(mat.opacity))
    assert_true(abs(mat.specular_factor - Float32(1.0)) < Float32(1e-4), "preset=pbr must keep KHR PBR specular_factor=1.0, got " + String(mat.specular_factor))

    # P45-G1b: preset="pbr" without clearcoat/opacity defaults to clearcoat=0.0, opacity=1.0
    var r_pbr_def = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        2,
        "material.create_procedural",
        '{"name":"PlainPbr","preset":"pbr","color":[0.6,0.4,0.2],"roughness":0.35,"metallic":0.25}',
    )
    assert_true(_extract_result_ok(r_pbr_def))
    var mat_def = studio.proc_materials.get("PlainPbr").value().stage_mat.asset.copy()
    assert_true(abs(mat_def.metallic - Float32(0.25)) < Float32(1e-4))
    assert_true(abs(mat_def.clearcoat - Float32(0.0)) < Float32(1e-4))
    assert_true(abs(mat_def.opacity - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(mat_def.specular_factor - Float32(1.0)) < Float32(1e-4))

    # P45-N1: sun_elevation=89.5 preserved when subsequent call updates only sun_azimuth
    var r_el895 = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        3,
        "render.set_atmosphere",
        '{"sun_azimuth":45.0,"sun_elevation":89.5}',
    )
    assert_true(_extract_result_ok(r_el895))
    var r_az_only = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        4,
        "render.set_atmosphere",
        '{"sun_azimuth":135.0}',
    )
    assert_true(_extract_result_ok(r_az_only))
    var el_got = asin(studio.art_env.sun_dir.y) * Float32(57.2957795)
    assert_true(abs(el_got - Float32(89.5)) < Float32(0.15), "elevation 89.5 should not clamp down to 89.0, got " + String(el_got))

    # P45-N2: sun_color-only update preserves prior sun_intensity magnitude
    var r_si = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        5,
        "render.set_atmosphere",
        '{"sun_intensity":10.0}',
    )
    assert_true(_extract_result_ok(r_si))
    var r_sc = _mcp_call(
        mcp,
        studio,
        assets,
        pool,
        6,
        "render.set_atmosphere",
        '{"sun_color":[1.0,0.5,0.25]}',
    )
    assert_true(_extract_result_ok(r_sc))
    assert_true(
        abs(studio.art_env.sun_radiance.x - Float32(10.0)) < Float32(1e-3)
        and abs(studio.art_env.sun_radiance.y - Float32(5.0)) < Float32(1e-3)
        and abs(studio.art_env.sun_radiance.z - Float32(2.5)) < Float32(1e-3),
        "sun_color-only update must preserve sun_intensity=10.0",
    )


def main() raises:
    test_art_mcp_tools_registered_and_mutating()
    print("[PASS] test_art_mcp_tools_registered_and_mutating")
    test_mood_atmosphere_aliases_and_errors()
    print("[PASS] test_mood_atmosphere_aliases_and_errors")
    test_procedural_mesh_material_override_and_bindless_slots()
    print("[PASS] test_procedural_mesh_material_override_and_bindless_slots")
    test_light_spawn_camera_set_view_and_errors()
    print("[PASS] test_light_spawn_camera_set_view_and_errors")
    test_batch_apply_atomic_rollback_undo_and_single_gate()
    print("[PASS] test_batch_apply_atomic_rollback_undo_and_single_gate")
    test_capture_viewport_pixel_diffs_and_clamp()
    print("[PASS] test_capture_viewport_pixel_diffs_and_clamp")
    test_scene_save_load_art_env_and_camera_roundtrip()
    print("[PASS] test_scene_save_load_art_env_and_camera_roundtrip")
    test_set_atmosphere_and_param_aliases_adversarial()
    print("[PASS] test_set_atmosphere_and_param_aliases_adversarial")
    test_create_procedural_pbr_and_atmosphere_edge_guards()
    print("[PASS] test_create_procedural_pbr_and_atmosphere_edge_guards")
    print("[ALL PASS] M4B Studio Art MCP v2 Regression Suite (9/9)")
