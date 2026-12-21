"""Standalone Regression Suite for Bet A — Closed-Loop AI 3D Mastery (`tests/test_flint_v5_ai_closed_loop.mojo`).

Verifies all 5 Bet A deliverables end-to-end under `-O3 --fp-mode contract=off --Werror`:
  1. Pure-Mojo base64 encoder, inline MCP `image` content blocks (size-capped below `MAX_MCP_MESSAGE_BYTES`),
     and `render.capture_multiview` (presets, atomic camera restore, Set-of-Mark badges, FLIP diff panel,
     <2 ms exposure/luminance/framing telemetry).
  2. `scene.inspect_semantic`, `ecs.inspect_components` (including POD schemas), `tweaks.list`/`tweaks.set`,
     and MCP `resources/list`, `resources/read`, `prompts/list`, `prompts/get` (`flint://` URIs & templates).
  3. Deterministic spatial constraint & layout solver (`flint.procedural.layout_solver` + `scene.solve_layout`):
     anchors, relational/NavMesh corridor constraints, parametric arrangements, cloned-`PhysicsWorld`
     micro-settle pass, `dry_run: true` `AgentTheatre3D` ghost previews, and `scene.batch_apply` allowlist.
  4. 100x-realtime agentic playtest harness (`pie.inject_input` & `pie.run_playtest`): scripted & NavMesh
     bots, per-tick invariants, `.flrp` repro verification, `ProblemStore` diagnostics, atomic `pie_stop()`.
  5. Updated `agent_launch.mojo` role briefs (`ROLE_SCENE_BUILDER`, `ROLE_LOOKDEV_ARTIST`, `ROLE_QA_PLAYTESTER`).
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import decode_png
from flint.assets.json import parse_json
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.replay import ByteReader, count_ticks, decode_header
from flint.devtools.mcp_transport import (
    MAX_MCP_MESSAGE_BYTES,
    MCP_GATE_AUTO,
    MCP_GATE_MUTATING,
    _mcp_tool_result,
    base64_encode,
    base64_encode_list,
    mcp_tool_allowed_in_batch,
    mcp_tool_is_mutating,
)
from flint.devtools.tweaks import TweakPanel
from flint.ecs.world import STORAGE_TABLE
from flint.input.input_map import InputMap
from flint.platform.os import file_size, get_time, make_dirs, read_bytes
from flint.procedural.layout_solver import (
    ARRANGE_RING_AROUND,
    FACE_POS_X,
    LayoutArrangement,
    LayoutConstraint,
    LayoutEntityProxy,
    solve_layout,
)
from flint.app.hot_reload import POD_FIELD_F32, POD_FIELD_INT, PodComponentSchema, PodFieldDesc
from flint.render.render_world import DebugLineBatch
from flint.studio.agent_bus import ROLE_LOOKDEV_ARTIST, ROLE_QA_PLAYTESTER, ROLE_SCENE_BUILDER
from flint.studio.agent_launch import role_brief, session_preamble
from flint.studio.agent_theatre_3d import emit_agent_viewport_3d_overlays
from flint.studio.studio_app import PIE_STOPPED, FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def _make_tmp_dir(tag: String) -> String:
    var pid = Int(external_call["getpid", Int32]())
    var ns = Int(get_time() * 1000000.0)
    var path = "/tmp/flint_bet_a_" + tag + "_" + String(pid) + "_" + String(ns)
    _ = make_dirs(path)
    return path


def _str_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _mcp_init(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
) raises -> String:
    var resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test_bet_a","version":"1.0"}}}',
        studio,
        assets,
        pool,
    )
    assert_true(resp.find('"protocolVersion":"2025-06-18"').or_else(-1) >= 0, "initialize failed: " + resp)
    return resp^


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


# ============================================================================
# 1. Base64 Encoder & Inline MCP Image Blocks
# ============================================================================

def test_base64_and_inline_mcp_image_blocks() raises:
    # RFC 4648 Section 10 test vectors
    assert_equal(base64_encode_list(_str_bytes("")), "")
    assert_equal(base64_encode_list(_str_bytes("f")), "Zg==")
    assert_equal(base64_encode_list(_str_bytes("fo")), "Zm8=")
    assert_equal(base64_encode_list(_str_bytes("foo")), "Zm9v")
    assert_equal(base64_encode_list(_str_bytes("foob")), "Zm9vYg==")
    assert_equal(base64_encode_list(_str_bytes("fooba")), "Zm9vYmE=")
    assert_equal(base64_encode_list(_str_bytes("foobar")), "Zm9vYmFy")

    # PNG magic bytes check (`\x89PNG\r\n\x1a\n` -> `iVBORw0KGgo=`)
    var png_magic = List[UInt8]()
    png_magic.append(0x89); png_magic.append(0x50); png_magic.append(0x4E); png_magic.append(0x47)
    png_magic.append(0x0D); png_magic.append(0x0A); png_magic.append(0x1A); png_magic.append(0x0A)
    assert_equal(base64_encode(Span(png_magic)), "iVBORw0KGgo=")

    # `_mcp_tool_result` inline image block & size bound well below MAX_MCP_MESSAGE_BYTES
    var res_img = _mcp_tool_result('{"ok":true}', is_error=False, structured=True, inline_image_b64="iVBORw0KGgo=")
    assert_true(res_img.find('"type":"image"').or_else(-1) >= 0, "expected inline image block")
    assert_true(res_img.find('"mimeType":"image/png"').or_else(-1) >= 0, "expected image/png mimeType")
    assert_true(res_img.find('"data":"iVBORw0KGgo="').or_else(-1) >= 0, "expected base64 payload")
    assert_true(res_img.find('"structuredContent":{"ok":true}').or_else(-1) >= 0, "expected structuredContent")

    # Oversized inline payload must be omitted cleanly so frame stays strictly < MAX_MCP_MESSAGE_BYTES
    var huge = List[UInt8](length=MAX_MCP_MESSAGE_BYTES, fill=UInt8(65))
    var huge_s = String(unsafe_from_utf8=huge)
    var res_capped = _mcp_tool_result('{"ok":true}', is_error=False, structured=True, inline_image_b64=huge_s)
    assert_true(res_capped.byte_length() < MAX_MCP_MESSAGE_BYTES, "oversized inline image must be capped")
    assert_true(res_capped.find('"type":"image"').or_else(-1) < 0, "oversized inline image must be omitted")
    print("[PASS] test_base64_and_inline_mcp_image_blocks")


# ============================================================================
# 2. Multimodal `render.capture_multiview`, Set-of-Mark, FLIP & Telemetry
# ============================================================================

def test_render_capture_multiview_and_som_telemetry() raises:
    var tmp = _make_tmp_dir("multiview")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=tmp)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _ = _mcp_init(mcp, studio, assets, pool)

    # Spawn a pedestal and hero cube on top
    var ped_id = studio.spawn_entity("Pedestal", position=Vec3(0.0, 0.5, 0.0), scale=Vec3(2.0, 1.0, 2.0), base_color=Vec3(0.5, 0.52, 0.56))
    var hero_id = studio.spawn_entity("HeroCube", position=Vec3(0.0, 1.5, 0.0), scale=Vec3(1.0, 1.0, 1.0), base_color=Vec3(0.9, 0.4, 0.2))
    var hero_ed = studio.editor_id_of(hero_id)
    _ = ped_id

    # Save exact camera, undo depth, and dirty state before read-only multiview capture
    studio.look_at(Vec3(4.5, 3.2, 6.0), Vec3(0.0, 1.0, 0.0))
    studio.fov_y_deg = Float32(52.0)
    studio.dirty = False
    var cam_pos_before = studio.cam_pos
    var cam_tgt_before = studio.cam_target
    var fov_before = studio.fov_y_deg
    var undo_before = len(studio.undo_stack)

    # 1. turntable_4 with Set-of-Mark + inline image + output PNG
    var r_mv = _mcp_call(
        mcp, studio, assets, pool, 10, "render.capture_multiview",
        '{"preset":"turntable_4","width":512,"height":288,"annotate_som":true,"inline_image":true,"output_path":"build/mv_turn.png"}'
    )
    assert_true(r_mv.find('"isError":false').or_else(-1) >= 0 and r_mv.find('"ok":true').or_else(-1) >= 0, "turntable_4 failed: " + r_mv)
    assert_true(r_mv.find('"type":"image"').or_else(-1) >= 0 and r_mv.find('"mimeType":"image/png"').or_else(-1) >= 0, "inline image block missing")
    assert_true(r_mv.find('"data":"iVBORw0KGgo').or_else(-1) >= 0, "inline base64 must start with valid PNG header")
    assert_true(r_mv.byte_length() < MAX_MCP_MESSAGE_BYTES, "multiview MCP response must stay under 4 MiB")
    assert_true(r_mv.find('"view_count":4').or_else(-1) >= 0, "turntable_4 must capture 4 views")
    assert_true(r_mv.find('"camera_restored":true').or_else(-1) >= 0, "camera_restored must be true")
    assert_true(r_mv.find('"luminance_p50"').or_else(-1) >= 0 and r_mv.find('"clipped_white_ratio"').or_else(-1) >= 0, "telemetry missing")
    assert_true(r_mv.find('"hero_thirds_offset"').or_else(-1) >= 0 and r_mv.find('"per_entity_coverage"').or_else(-1) >= 0, "framing telemetry missing")

    # Verify atomic camera restore without dirtying undo
    assert_true((studio.cam_pos - cam_pos_before).length() < Float32(1.0e-5), "cam_pos not restored atomically")
    assert_true((studio.cam_target - cam_tgt_before).length() < Float32(1.0e-5), "cam_target not restored atomically")
    assert_true(abs(studio.fov_y_deg - fov_before) < Float32(1.0e-5), "fov_y_deg not restored atomically")
    assert_equal(len(studio.undo_stack), undo_before)
    assert_false(studio.dirty)

    # Verify saved PNG is decodable and matches contact sheet dims
    var png_path = tmp + "/build/mv_turn.png"
    var png_raw = read_bytes(png_path)
    var dec = decode_png(png_raw, 4096)
    assert_true(dec.valid and dec.width == 512 and dec.height == 288, "multiview PNG invalid dims")

    # 2. Capture a reference hero PNG via render.capture_viewport (with inline_image: true)
    var r_ref = _mcp_call(
        mcp, studio, assets, pool, 11, "render.capture_viewport",
        '{"output_path":"build/ref_hero.png","width":256,"height":144,"inline_image":true}'
    )
    assert_true(r_ref.find('"ok":true').or_else(-1) >= 0 and r_ref.find('"type":"image"').or_else(-1) >= 0, "capture_viewport inline_image failed")

    # 3. Call render.capture_multiview with preset=closeup (by editor_id) + reference_path FLIP diff panel
    var r_cu = _mcp_call(
        mcp, studio, assets, pool, 12, "render.capture_multiview",
        '{"preset":"closeup","editor_id":' + String(hero_ed) + ',"width":256,"height":144,"reference_path":"build/ref_hero.png","output_path":"build/mv_closeup_flip.png","inline_image":true}'
    )
    assert_true(r_cu.find('"ok":true').or_else(-1) >= 0 and r_cu.find('"has_flip_diff":true').or_else(-1) >= 0, "closeup FLIP diff failed: " + r_cu)
    var dec_flip = decode_png(read_bytes(tmp + "/build/mv_closeup_flip.png"), 4096)
    assert_true(dec_flip.valid and dec_flip.width == 512 and dec_flip.height == 144, "FLIP diff panel should append beside single view")

    # 4. ortho_top and explicit views[]
    var r_top = _mcp_call(mcp, studio, assets, pool, 13, "render.capture_multiview", '{"preset":"ortho_top","width":256,"height":144,"inline_image":false}')
    assert_true(r_top.find('"ok":true').or_else(-1) >= 0 and r_top.find('"view_count":1').or_else(-1) >= 0, "ortho_top failed")
    var r_exp = _mcp_call(
        mcp, studio, assets, pool, 14, "render.capture_multiview",
        '{"views":[{"label":"CUSTOM_A","eye":[3,2,4],"target":[0,1,0],"fov_deg":50},{"label":"CUSTOM_B","eye":[-3,2,4],"target":[0,1,0],"fov_deg":50}],"width":320,"height":160,"inline_image":false}'
    )
    assert_true(r_exp.find('"ok":true').or_else(-1) >= 0 and r_exp.find('"view_count":2').or_else(-1) >= 0 and r_exp.find('CUSTOM_A').or_else(-1) >= 0, "explicit views failed")

    # 5. Read-only gate verification: under MCP_GATE_MUTATING, inline capture_multiview passes without approval
    assert_false(mcp_tool_is_mutating("render.capture_multiview"))
    mcp.set_gate_mode(MCP_GATE_MUTATING)
    var r_ro = _mcp_call(mcp, studio, assets, pool, 15, "render.capture_multiview", '{"preset":"hero","width":192,"height":108,"inline_image":true}')
    assert_true(r_ro.find('"ok":true').or_else(-1) >= 0, "read-only capture_multiview must pass MCP_GATE_MUTATING")
    var r_bad = _mcp_call(mcp, studio, assets, pool, 16, "render.capture_multiview", '{"preset":"hero","output_path":"outside_scratch.png"}')
    assert_true(r_bad.find('"approval_required":true').or_else(-1) >= 0, "capture_multiview writing outside build/captures must require approval")

    print("[PASS] test_render_capture_multiview_and_som_telemetry")


# ============================================================================
# 3. Semantic Scene Audit, `ecs.inspect_components`, `tweaks.*` & `flint://` Resources/Prompts
# ============================================================================

def test_semantic_audit_components_tweaks_and_resources() raises:
    var tmp = _make_tmp_dir("semantic")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=tmp)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    var init_resp = _mcp_init(mcp, studio, assets, pool)

    # Verify initialize advertises tools, resources, and prompts capabilities
    assert_true(init_resp.find('"resources"').or_else(-1) >= 0 and init_resp.find('"prompts"').or_else(-1) >= 0, "initialize must advertise resources and prompts: " + init_resp)

    # Spawn a grounded entity, a floating entity (> 2 cm above ground), an interpenetrating pair, and an off-frustum entity
    studio.has_ground_plane = True
    studio.ground_plane_y = Float32(0.0)
    studio.look_at(Vec3(0.0, 2.5, 8.0), Vec3(0.0, 1.0, 0.0))

    var e_ground = studio.spawn_entity("Crate_Grounded", position=Vec3(0.0, 0.5, 0.0), scale=Vec3(1.0, 1.0, 1.0))
    var e_float = studio.spawn_entity("Lantern_Floating", position=Vec3(0.0, 3.0, 0.0), scale=Vec3(0.6, 0.6, 0.6))
    var e_pen_a = studio.spawn_entity("Wall_A", position=Vec3(3.0, 0.5, 0.0), scale=Vec3(1.0, 1.0, 1.0))
    var e_pen_b = studio.spawn_entity("Pillar_Pen", position=Vec3(3.2, 0.5, 0.0), scale=Vec3(1.0, 1.0, 1.0))
    var e_behind = studio.spawn_entity("Hidden_Behind", position=Vec3(0.0, 0.5, 25.0), scale=Vec3(1.0, 1.0, 1.0))
    _ = e_float; _ = e_pen_a; _ = e_pen_b; _ = e_behind

    # Bake NavMesh and run scene.inspect_semantic
    var r_nav = _mcp_call(mcp, studio, assets, pool, 20, "nav.bake", "{}")
    assert_true(r_nav.find('"ok":true').or_else(-1) >= 0, "nav.bake failed")

    var r_sem = _mcp_call(mcp, studio, assets, pool, 21, "scene.inspect_semantic", '{"radius_m":50.0}')
    assert_true(r_sem.find('"ok":true').or_else(-1) >= 0, "scene.inspect_semantic failed: " + r_sem)
    var d_sem = parse_json(_str_bytes(r_sem))
    assert_true(d_sem.valid, "semantic response JSON invalid")
    var sc_node = d_sem.object_get(d_sem.object_get(d_sem.root, "result"), "structuredContent")
    assert_true(d_sem.integer(d_sem.object_get(sc_node, "floating_count"), 0) >= 1, "must detect floating entity > 2 cm")
    assert_true(d_sem.integer(d_sem.object_get(sc_node, "penetration_count"), 0) >= 1, "must detect interpenetrating pair")
    assert_true(d_sem.integer(d_sem.object_get(sc_node, "off_frustum_count"), 0) >= 1, "must detect off-frustum entity")
    assert_true(r_sem.find('"aabb_min"').or_else(-1) >= 0 and r_sem.find('"irradiance"').or_else(-1) >= 0 and r_sem.find('"nav_walkable"').or_else(-1) >= 0, "missing semantic fields")
    assert_true(r_sem.find('"relations":[').or_else(-1) >= 0, "missing symbolic pairwise relations")

    # Register a custom POD component and verify ecs.inspect_components returns both built-in and POD codecs
    var pod_schema = PodComponentSchema("GameHealthPod", byte_size=12, alignment=4, storage_mode=STORAGE_TABLE)
    assert_true(pod_schema.add_field(PodFieldDesc("hp", POD_FIELD_INT, 0, 8)), "add_field hp failed")
    assert_true(pod_schema.add_field(PodFieldDesc("armor", POD_FIELD_F32, 8, 4)), "add_field armor failed")
    assert_true(studio.registry.register_pod_schema(pod_schema), "failed to register POD schema")
    var ent_g = studio.resolve_entity(e_ground)
    assert_true(studio.registry.insert_default_on_entity(studio.app.world, ent_g, "GameHealthPod"), "failed to attach POD component")

    var r_comp = _mcp_call(
        mcp, studio, assets, pool, 22, "ecs.inspect_components",
        '{"editor_id":' + String(studio.editor_id_of(e_ground)) + "}"
    )
    assert_true(r_comp.find('"ok":true').or_else(-1) >= 0, "ecs.inspect_components failed: " + r_comp)
    assert_true(r_comp.find('"GameHealthPod"').or_else(-1) >= 0 and r_comp.find('"LocalTransform"').or_else(-1) >= 0, "must expose both built-in and POD components: " + r_comp)

    # TweakPanel inspection & live mutation (`tweaks.list` / `tweaks.set`)
    var tp = TweakPanel(path=tmp + "/tweaks.cfg")
    _ = tp.number("lighting.sun_gain", Float32(1.5), Float32(0.0), Float32(5.0), Float32(0.1))
    _ = tp.toggle("lighting.fog_on", True)
    var opts = List[String]()
    opts.append(String("warm")); opts.append(String("cool")); opts.append(String("noir"))
    _ = tp.choice("look.grade", opts^)
    _ = tp.action("debug.respawn")
    studio.app.insert_resource[TweakPanel](tp^)

    var r_tl = _mcp_call(mcp, studio, assets, pool, 23, "tweaks.list", '{"group":"lighting"}')
    assert_true(r_tl.find('"ok":true').or_else(-1) >= 0 and r_tl.find('"lighting.sun_gain"').or_else(-1) >= 0 and r_tl.find('"look.grade"').or_else(-1) < 0, "tweaks.list group filter failed")

    var r_ts1 = _mcp_call(mcp, studio, assets, pool, 24, "tweaks.set", '{"name":"lighting.sun_gain","value":2.8}')
    assert_true(r_ts1.find('"ok":true').or_else(-1) >= 0, "tweaks.set number failed")
    var r_ts2 = _mcp_call(mcp, studio, assets, pool, 25, "tweaks.set", '{"name":"look.grade","value":"noir"}')
    assert_true(r_ts2.find('"ok":true').or_else(-1) >= 0 and r_ts2.find('"shown_value":"noir"').or_else(-1) >= 0, "tweaks.set choice failed")
    var r_ts3 = _mcp_call(mcp, studio, assets, pool, 26, "tweaks.set", '{"name":"lighting.fog_on","value":false}')
    assert_true(r_ts3.find('"ok":true').or_else(-1) >= 0 and r_ts3.find('"shown_value":"off"').or_else(-1) >= 0, "tweaks.set toggle failed")
    var r_ts4 = _mcp_call(mcp, studio, assets, pool, 27, "tweaks.set", '{"name":"debug.respawn","press":true}')
    assert_true(r_ts4.find('"ok":true').or_else(-1) >= 0, "tweaks.set action press failed")
    var tp_ptr = studio.app.resources.get_ptr_mut[TweakPanel]()
    assert_true(Bool(tp_ptr) and abs(tp_ptr.value()[unsafe_offset=0].get("lighting.sun_gain") - Float32(2.8)) < Float32(0.05))
    assert_true(tp_ptr.value()[unsafe_offset=0].fired("debug.respawn"))

    # MCP resources/list & resources/read (`flint://scene/digest`, `flint://project/schema`, `flint://docs/art_recipes`)
    var r_rl = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":30,"method":"resources/list","params":{}}', studio, assets, pool)
    assert_true(r_rl.find("flint://scene/digest").or_else(-1) >= 0 and r_rl.find("flint://project/schema").or_else(-1) >= 0 and r_rl.find("flint://docs/art_recipes").or_else(-1) >= 0, "resources/list missing URIs")

    var r_rd1 = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":31,"method":"resources/read","params":{"uri":"flint://scene/digest"}}', studio, assets, pool)
    assert_true(r_rd1.find("Crate_Grounded").or_else(-1) >= 0 and r_rd1.find("live_entities").or_else(-1) >= 0, "scene/digest read failed")

    var r_rd2 = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":32,"method":"resources/read","params":{"uri":"flint://project/schema"}}', studio, assets, pool)
    assert_true(r_rd2.find("GameHealthPod").or_else(-1) >= 0 and r_rd2.find("lighting.sun_gain").or_else(-1) >= 0 and r_rd2.find("input_actions").or_else(-1) >= 0, "project/schema read failed")

    var r_rd3 = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":33,"method":"resources/read","params":{"uri":"flint://docs/art_recipes#SurfaceShader"}}', studio, assets, pool)
    assert_true(r_rd3.find("Art Recipes").or_else(-1) >= 0 and r_rd3.find("SurfaceShader").or_else(-1) >= 0, "docs/art_recipes read failed")

    # MCP prompts/list & prompts/get (all 4 hydrated templates)
    var r_pl = mcp.handle_jsonrpc('{"jsonrpc":"2.0","id":34,"method":"prompts/list","params":{}}', studio, assets, pool)
    assert_true(
        r_pl.find("compose-scene").or_else(-1) >= 0
        and r_pl.find("lookdev-audit").or_else(-1) >= 0
        and r_pl.find("debug-gameplay").or_else(-1) >= 0
        and r_pl.find("web-export").or_else(-1) >= 0,
        "prompts/list missing templates",
    )
    var pnames = [String("compose-scene"), String("lookdev-audit"), String("debug-gameplay"), String("web-export")]
    for pi in range(len(pnames)):
        var r_pg = mcp.handle_jsonrpc(
            '{"jsonrpc":"2.0","id":' + String(35 + pi) + ',"method":"prompts/get","params":{"name":"' + pnames[pi] + '","arguments":{}}}',
            studio, assets, pool,
        )
        assert_true(r_pg.find('"messages":[').or_else(-1) >= 0 and r_pg.find('"role":"user"').or_else(-1) >= 0, "prompts/get failed for " + pnames[pi])

    print("[PASS] test_semantic_audit_components_tweaks_and_resources")


# ============================================================================
# 4. Deterministic Spatial Constraint Solver (`layout_solver` & `scene.solve_layout`)
# ============================================================================

def test_deterministic_layout_solver_and_ghost_preview() raises:
    # Direct unit test of `solve_layout` determinism, constraints & arrangements
    var proxies = List[LayoutEntityProxy]()
    proxies.append(LayoutEntityProxy(0, 1, "Table", Vec3(0.0, 0.5, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0), Vec3(2.0, 0.5, 2.0), Float32(0.0), False, -1))
    proxies.append(LayoutEntityProxy(1, 2, "LampA", Vec3(5.0, 4.0, 5.0), Quat.identity(), Vec3(1.0, 1.0, 1.0), Vec3(0.25, 0.4, 0.25), Float32(1.0), True, -1))
    proxies.append(LayoutEntityProxy(2, 3, "LampB", Vec3(5.0, 4.0, 5.0), Quat.identity(), Vec3(1.0, 1.0, 1.0), Vec3(0.25, 0.4, 0.25), Float32(1.0), True, -1))
    proxies.append(LayoutEntityProxy(3, 4, "CrateSide", Vec3(-3.0, 0.5, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0), Vec3(0.5, 0.5, 0.5), Float32(0.0), True, -1))

    var arr = LayoutArrangement(ARRANGE_RING_AROUND)
    arr.target_entity_id = 0
    arr.radius_m = Float32(1.2)
    arr.face_inward = True

    var cs = List[LayoutConstraint]()
    cs.append(LayoutConstraint.on_top_of(0, subject_entity_id=1, margin_m=Float32(0.0)))
    cs.append(LayoutConstraint.on_top_of(0, subject_entity_id=2, margin_m=Float32(0.0)))
    cs.append(LayoutConstraint.flush_against(0, face=FACE_POS_X, offset_m=Float32(0.0), subject_entity_id=3))
    cs.append(LayoutConstraint.no_overlap(Float32(0.05)))
    cs.append(LayoutConstraint.keep_walkable_corridor(Vec3(0.0, 0.0, -5.0), Vec3(0.0, 0.0, 5.0), Float32(1.0)))

    var res1 = solve_layout(proxies, cs, arrangement=arr, seed=42, settle_ticks=0)
    var res2 = solve_layout(proxies, cs, arrangement=arr, seed=42, settle_ticks=0)
    assert_equal(len(res1.transforms), 3)
    # Bit-exact determinism across runs with same seed
    for i in range(len(res1.transforms)):
        assert_equal(res1.transforms[i].position.x, res2.transforms[i].position.x)
        assert_equal(res1.transforms[i].position.y, res2.transforms[i].position.y)
        assert_equal(res1.transforms[i].position.z, res2.transforms[i].position.z)
    # LampA & LampB rest cleanly on top of Table (top y = 1.0 -> center y = 1.0 + 0.4 = 1.4)
    assert_true(abs(res1.transforms[0].position.y - Float32(1.4)) < Float32(0.02), "LampA not grounded on Table top")
    assert_true(abs(res1.transforms[1].position.y - Float32(1.4)) < Float32(0.02), "LampB not grounded on Table top")
    # CrateSide flush against +X face of Table (table max_x = 2.0 -> crate min_x = pos.x - half_extents.x == 2.0)
    var crate_min_x = res1.transforms[2].position.x - res1.transforms[2].half_extents.x
    assert_true(abs(crate_min_x - Float32(2.0)) < Float32(0.03), "CrateSide not flush against +X face: min_x=" + String(crate_min_x))
    assert_true(res1.corridor_clear, "walkable corridor should be clear")

    # End-to-end MCP `scene.solve_layout`: dry_run ghost preview -> physics micro-settle -> batch_apply
    var tmp = _make_tmp_dir("layout")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=tmp)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _ = _mcp_init(mcp, studio, assets, pool)

    var plinth = studio.spawn_entity("Altar_Plinth", position=Vec3(0.0, 0.5, 0.0), scale=Vec3(3.0, 1.0, 3.0))
    var lan1 = studio.spawn_entity("Lantern_1", position=Vec3(4.0, 4.0, 4.0), scale=Vec3(0.4, 0.6, 0.4), mass=Float32(1.0))
    var lan2 = studio.spawn_entity("Lantern_2", position=Vec3(4.1, 4.0, 4.1), scale=Vec3(0.4, 0.6, 0.4), mass=Float32(1.0))
    var ed_plinth = studio.editor_id_of(plinth)
    var ed_l1 = studio.editor_id_of(lan1)
    var ed_l2 = studio.editor_id_of(lan2)
    _ = _mcp_call(mcp, studio, assets, pool, 40, "nav.bake", "{}")

    # 1. dry_run: true must NOT mutate entity positions or undo stack, and MUST emit AgentTheatre3D ghosts!
    var p1_before = studio.entities[lan1].translation
    var undo_before = len(studio.undo_stack)
    var r_dry = _mcp_call(
        mcp, studio, assets, pool, 41, "scene.solve_layout",
        '{"seed":7,"dry_run":true,"editor_ids":[' + String(ed_l1) + "," + String(ed_l2) + '],'
        + '"arrangement":{"kind":"ring_around","target_editor_id":' + String(ed_plinth) + ',"radius_m":0.9,"face_inward":true},'
        + '"constraints":[{"kind":"on_top_of","target_editor_id":' + String(ed_plinth) + '},{"kind":"no_overlap","clearance_m":0.1}]}'
    )
    assert_true(r_dry.find('"ok":true').or_else(-1) >= 0 and r_dry.find('"dry_run":true').or_else(-1) >= 0, "dry_run solve_layout failed: " + r_dry)
    assert_true(r_dry.find('"ghost_preview_count":2').or_else(-1) >= 0, "dry_run must queue 2 ghost previews")
    assert_true((studio.entities[lan1].translation - p1_before).length() < Float32(1.0e-5), "dry_run must not mutate entity transforms")
    assert_equal(len(studio.undo_stack), undo_before)

    var dlines = DebugLineBatch()
    var ghost_segs = emit_agent_viewport_3d_overlays(studio.agent_bus, dlines, Float32(0.5))
    assert_true(ghost_segs > 0, "AgentTheatre3D must render >0 wireframe ghost segments for dry_run preview")

    # 2. Commit with cloned-PhysicsWorld micro-settle (`settle_ticks: 30`)
    var r_settle = _mcp_call(
        mcp, studio, assets, pool, 42, "scene.solve_layout",
        '{"seed":7,"dry_run":false,"settle_ticks":30,"editor_ids":[' + String(ed_l1) + "," + String(ed_l2) + '],'
        + '"arrangement":{"kind":"grid_on","target_editor_id":' + String(ed_plinth) + ',"cols":2,"spacing_x":1.0,"spacing_z":1.0},'
        + '"constraints":[{"kind":"on_top_of","target_editor_id":' + String(ed_plinth) + '},{"kind":"no_overlap","clearance_m":0.05}]}'
    )
    assert_true(r_settle.find('"ok":true').or_else(-1) >= 0 and r_settle.find('"settled_ticks":30').or_else(-1) >= 0, "settle_ticks solve_layout failed: " + r_settle)
    assert_true(studio.entities[lan1].translation.y < Float32(2.0) and studio.entities[lan1].translation.y > Float32(0.9), "Lantern_1 must settle onto plinth top")

    # 3. Verify scene.solve_layout is allowlisted in scene.batch_apply and atomically undoable
    assert_true(mcp_tool_allowed_in_batch("scene.solve_layout"))
    var hash_pre_batch = studio.state_hash()
    var r_batch = _mcp_call(
        mcp, studio, assets, pool, 43, "scene.batch_apply",
        '{"label":"Atomic Layout Batch","ops":[{"tool":"scene.solve_layout","arguments":{"seed":9,"editor_ids":['
        + String(ed_l1) + "," + String(ed_l2) + '],"arrangement":{"kind":"along_path","waypoints":[[-2,0,0],[2,0,0]]},"constraints":[{"kind":"drop_to_surface","max_drop_m":10.0}]}}]}'
    )
    assert_true(r_batch.find('"ok":true').or_else(-1) >= 0 and r_batch.find('"applied":1').or_else(-1) >= 0, "scene.solve_layout inside scene.batch_apply failed: " + r_batch)
    assert_true(studio.undo(), "undo of batch_apply layout failed")
    assert_equal(studio.state_hash(), hash_pre_batch)

    print("[PASS] test_deterministic_layout_solver_and_ghost_preview")


# ============================================================================
# 5. 100x-Realtime Agentic Playtest Harness (`pie.inject_input`, `pie.run_playtest`) & Agent Briefs
# ============================================================================

def test_100x_playtest_harness_and_agent_launch_briefs() raises:
    var tmp = _make_tmp_dir("playtest")
    var studio = FlintStudioState()
    studio.allow_lazy_headless_vulkan = False
    studio.has_ground_plane = True
    studio.ground_plane_y = Float32(0.0)
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=tmp)
    mcp.set_gate_mode(MCP_GATE_AUTO)
    _ = _mcp_init(mcp, studio, assets, pool)

    # Spawn Player + Goal Trigger
    var player_id = studio.spawn_entity("Player", position=Vec3(0.0, 0.5, 0.0), scale=Vec3(0.8, 1.0, 0.8), mass=Float32(0.0))
    var goal_id = studio.spawn_entity("GoalTrigger", position=Vec3(2.5, 0.5, 0.0), scale=Vec3(1.2, 1.2, 1.2), mass=Float32(0.0))
    studio.entities[goal_id].is_trigger = True
    var ed_player = studio.editor_id_of(player_id)
    var ed_goal = studio.editor_id_of(goal_id)

    # 1. Interactive `pie.inject_input` inside active PIE
    var r_play = _mcp_call(mcp, studio, assets, pool, 50, "studio.pie_control", '{"action":"play"}')
    assert_true(r_play.find('"ok":true').or_else(-1) >= 0, "pie_play failed")
    var r_inj = _mcp_call(
        mcp, studio, assets, pool, 51, "pie.inject_input",
        '{"action":"move_hero","axis_2d":[1.0,0.0],"key":87,"hold_ticks":5,"step_ticks":true}'
    )
    assert_true(r_inj.find('"ok":true').or_else(-1) >= 0 and r_inj.find('"ticks_advanced":5').or_else(-1) >= 0, "pie.inject_input failed: " + r_inj)
    var imap_ptr = studio.app.resources.get_ptr[InputMap]()
    assert_true(Bool(imap_ptr) and imap_ptr.value()[unsafe_offset=0]._action_index("move_hero") >= 0, "InputMap must have injected action")
    var r_stop = _mcp_call(mcp, studio, assets, pool, 52, "studio.pie_control", '{"action":"stop"}')
    assert_true(r_stop.find('"ok":true').or_else(-1) >= 0, "pie_stop failed")

    # 2. Passing 100x-realtime NavMesh-guided playtest reaching GoalTrigger
    var pre_authoring_hash = studio.state_hash()
    var r_pass = _mcp_call(
        mcp, studio, assets, pool, 53, "pie.run_playtest",
        '{"mode":"navigate_to","player_editor_id":' + String(ed_player) + ',"goal_editor_id":' + String(ed_goal)
        + ',"max_ticks":180,"move_speed":6.0,"replay_path":"build/pass_run.flrp",'
        + '"invariants":{"no_fall_below_y":-5.0,"no_nan_state":true,"trigger_reached":{"editor_id":' + String(ed_goal) + ',"within_ticks":180}}}'
    )
    assert_true(r_pass.find('"ok":true').or_else(-1) >= 0 and r_pass.find('"passed":true').or_else(-1) >= 0, "passing playtest failed: " + r_pass)
    assert_true(r_pass.find('"trigger_reached":true').or_else(-1) >= 0, "GoalTrigger should be reached")
    assert_true(r_pass.find('"restored_exact":true').or_else(-1) >= 0, "atomic pie_stop must restore exact authoring state")
    assert_equal(studio.pie.mode, PIE_STOPPED)
    assert_equal(studio.state_hash(), pre_authoring_hash)

    # Verify .flrp binary replay file is valid and parseable by `flint.core.replay`
    var flrp_bytes = read_bytes(tmp + "/build/pass_run.flrp")
    assert_true(len(flrp_bytes) > 64, "pass_run.flrp missing or too small")
    var br = ByteReader(flrp_bytes^)
    var hdr = decode_header(br)
    assert_true(hdr.valid and len(hdr.blobs) >= 1, "decode_header failed on pass_run.flrp")
    assert_true(count_ticks(br) > 0, "pass_run.flrp must record >0 simulation ticks")

    # 3. Failing playtest: dynamic body falling below `no_fall_below_y` -> writes .flrp, ProblemStore diagnostics, failure PNG, and restores exact scene!
    studio.has_ground_plane = False
    var faller_id = studio.spawn_entity("FallingProp", position=Vec3(0.0, 0.0, -3.0), scale=Vec3(0.5, 0.5, 0.5), mass=Float32(2.0))
    var pre_fail_hash = studio.state_hash()
    var r_fail = _mcp_call(
        mcp, studio, assets, pool, 54, "pie.run_playtest",
        '{"mode":"scripted","player_entity_id":' + String(faller_id) + ',"max_ticks":120,"replay_path":"build/fall_repro.flrp",'
        + '"capture_on_failure":true,"inline_image":true,'
        + '"invariants":{"no_fall_below_y":-1.0,"no_nan_state":true}}'
    )
    assert_true(r_fail.find('"ok":true').or_else(-1) >= 0 and r_fail.find('"passed":false').or_else(-1) >= 0, "falling playtest must report passed=false: " + r_fail)
    assert_true(r_fail.find("no_fall_below_y violated").or_else(-1) >= 0, "must report no_fall_below_y violation")
    assert_true(r_fail.find('"restored_exact":true').or_else(-1) >= 0, "failing playtest must still atomically restore authoring scene")
    assert_true(r_fail.find('"type":"image"').or_else(-1) >= 0, "failing playtest with inline_image=true must attach failure PNG")
    assert_true(file_size(tmp + "/build/fall_repro.flrp") > 64, "fall_repro.flrp must be written")
    assert_equal(studio.pie.mode, PIE_STOPPED)
    assert_equal(studio.state_hash(), pre_fail_hash)

    # Verify ProblemStore diagnostics are surfaced via `code.diagnostics`
    var r_diag = _mcp_call(mcp, studio, assets, pool, 55, "code.diagnostics", '{"severity":"error"}')
    assert_true(r_diag.find('"ok":true').or_else(-1) >= 0 and r_diag.find("no_fall_below_y violated").or_else(-1) >= 0, "code.diagnostics must surface playtest failure: " + r_diag)

    # 4. Failing playtest: stagnation_stuck_ticks detection on blocked scripted bot
    studio.has_ground_plane = True
    var r_stuck = _mcp_call(
        mcp, studio, assets, pool, 56, "pie.run_playtest",
        '{"mode":"scripted","player_editor_id":' + String(ed_player) + ',"max_ticks":60,'
        + '"script":[{"start_tick":0,"hold_ticks":50,"action":"move_forward","pressed":true}],'
        + '"capture_on_failure":false,"invariants":{"stagnation_stuck_ticks":15}}'
    )
    assert_true(r_stuck.find('"passed":false').or_else(-1) >= 0 and r_stuck.find("stagnation_stuck_ticks violated").or_else(-1) >= 0, "stagnation_stuck_ticks failed: " + r_stuck)

    # 5. Updated agent_launch.mojo role briefs
    var b_scene = role_brief(ROLE_SCENE_BUILDER)
    var b_look = role_brief(ROLE_LOOKDEV_ARTIST)
    var b_qa = role_brief(ROLE_QA_PLAYTESTER)
    var pre = session_preamble(ROLE_SCENE_BUILDER, tmp)
    assert_true(b_scene.find("scene.inspect_semantic").or_else(-1) >= 0 and b_scene.find("scene.solve_layout").or_else(-1) >= 0 and b_scene.find("render.capture_multiview").or_else(-1) >= 0)
    assert_true(b_look.find("render.capture_multiview").or_else(-1) >= 0 and b_look.find("tweaks.list").or_else(-1) >= 0)
    assert_true(b_qa.find("pie.run_playtest").or_else(-1) >= 0 and b_qa.find("pie.inject_input").or_else(-1) >= 0 and b_qa.find(".flrp").or_else(-1) >= 0)
    assert_true(pre.find("flint://scene/digest").or_else(-1) >= 0 and pre.find("render.capture_multiview").or_else(-1) >= 0)

    print("[PASS] test_100x_playtest_harness_and_agent_launch_briefs")


def main() raises:
    test_base64_and_inline_mcp_image_blocks()
    test_render_capture_multiview_and_som_telemetry()
    test_semantic_audit_components_tweaks_and_resources()
    test_deterministic_layout_solver_and_ghost_preview()
    test_100x_playtest_harness_and_agent_launch_briefs()
    print("=== ALL BET A CLOSED-LOOP AI 3D MASTERY TESTS PASSED ===")
