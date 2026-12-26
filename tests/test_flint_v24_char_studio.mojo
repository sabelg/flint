"""Flint v24 Pure-Mojo Character Groom, Wardrobe & Conformance Test Suite (`test_flint_v24_char_studio.mojo`).

Verifies:
  1. 5-Layer Canonical Groom (`flint.anim.groom_v5`): procedural presets, semantic edits (`trim_groom_hem`,
     `edit_groom_zone_length`, `edit_groom_part`), barycentric scalp binding, topology-hash invalidation,
     lossless `.cbhair` v3 (`CBH3`) & `.cbbind` v1 (`CBB1`) binary CRC32 round-trip, Cosserat/XPBD hair
     dynamics with capsule collision, and Marschner strand ribbon + hair card mesh expansion.
  2. Wardrobe Conforming & Occluded Body Culling (`flint.anim.wardrobe_fit`): zero remaining pokethroughs
     on penetrating demo shirt, protected head/feet preservation, occluded torso triangle reduction.
  3. Bone Collision Capsule Auto-Fitting & Independent GLB Conformance Guard: role budgets (`hero`/`npc`/`crowd`),
     single-BIN structural verification, and rejection of corrupted/over-budget GLBs.
  4. Live Studio `McpServerV2` E2E: all 5 `char.*` tools, `#089` QA/Builder role allowlists, `MCP_GATE_MUTATING`,
     and real Studio entity spawning (`mesh_id > 0`).
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.groom_v5 import (
    GroomSimState,
    HairCollisionCapsule,
    ZONE_FRONT,
    bind_groom_to_head_mesh,
    build_canonical_groom_preset,
    build_canonical_head_mesh,
    decode_cbbind_v1,
    decode_cbhair_v3,
    edit_groom_part,
    edit_groom_zone_length,
    encode_cbbind_v1,
    encode_cbhair_v3,
    evaluate_bound_world_curves,
    groom_curves_to_ribbon_mesh,
    groom_preset_names,
    step_groom_cosserat_xpbd,
    trim_groom_hem,
)
from flint.anim.wardrobe_fit import (
    build_demo_dressed_character,
    conform_garment_to_body,
    cull_occluded_body_faces,
    fit_bone_collision_capsules,
    validate_glb_character_conformance,
)
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeModel, NativeNode
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.core.math import Vec3
from flint.devtools.mcp_transport import MCP_GATE_MUTATING
from flint.platform.os import make_dirs
from flint.studio.agent_bus import ROLE_QA_PLAYTESTER, ROLE_SCENE_BUILDER
from flint.studio.agent_director import (
    role_allows_mcp_tool,
    studio2_tool_is_mutating,
    studio_mcp_tool_is_mutating,
)
from flint.studio.studio_app import FlintStudioState
from flint.studio.studio_mcp_handlers import McpServerV2


def test_canonical_groom_binding_io_and_sim() raises:
    var presets = groom_preset_names()
    assert_equal(len(presets), 4)

    var g = build_canonical_groom_preset("platinum_bob", 64, 8)
    assert_true(g.ok and g.num_guides == 64 and g.points_per_guide == 8)
    var h0 = g.asset_hash()

    # Semantic edits mutate asset_hash cleanly
    var len_before = g.rest_length_m[0]
    trim_groom_hem(g, Float32(0.03))
    assert_true(g.rest_length_m[0] < len_before)
    assert_true(g.asset_hash() != h0)
    edit_groom_zone_length(g, ZONE_FRONT, Float32(0.9))
    edit_groom_part(g, Float32(0.2))

    # Lossless .cbhair v3 (CBH3) round-trip + CRC32 tamper detection
    var cbh_bytes = encode_cbhair_v3(g)
    var g_rt = decode_cbhair_v3(cbh_bytes)
    assert_true(g_rt.ok, "CBH3 decode failed: " + g_rt.error)
    assert_equal(g_rt.num_guides, g.num_guides)
    assert_equal(g_rt.asset_hash(), g.asset_hash())
    var tampered = cbh_bytes.copy()
    tampered[len(tampered) - 10] ^= UInt8(0xFF)
    assert_false(decode_cbhair_v3(tampered).ok, "Tampered CBH3 must fail CRC32")

    # Barycentric scalp binding + .cbbind v1 round-trip + automatic invalidation
    var head = build_canonical_head_mesh()
    var bind = bind_groom_to_head_mesh(g, head, "hero_01")
    assert_true(bind.ok and bind.is_valid_for(g, head))
    assert_true(bind.max_root_error_mm < Float32(6.0), "Root snap error too high: " + String(bind.max_root_error_mm))

    var cbb_bytes = encode_cbbind_v1(bind)
    var bind_rt = decode_cbbind_v1(cbb_bytes)
    assert_true(bind_rt.ok and bind_rt.is_valid_for(g, head), "CBB1 decode failed: " + bind_rt.error)

    # Topology change on target mesh MUST automatically invalidate binding
    var other_head = build_canonical_head_mesh(lat_segs=10, lon_segs=16)
    assert_false(bind_rt.is_valid_for(g, other_head), "Changed target topology must invalidate binding")

    # Cosserat/XPBD hair dynamics with head capsule collision
    var curves = evaluate_bound_world_curves(g, bind, head)
    assert_equal(len(curves), g.num_guides * g.points_per_guide)
    var sim = GroomSimState.from_bound_curves(g.num_guides, g.points_per_guide, curves)
    var caps = List[HairCollisionCapsule]()
    caps.append(HairCollisionCapsule(bind.head_center - Vec3(0.0, 0.04, 0.0), bind.head_center + Vec3(0.0, 0.04, 0.0), bind.head_radius_m * Float32(0.95)))
    for _ in range(10):
        step_groom_cosserat_xpbd(sim, g, caps, Float32(1.0 / 60.0), Vec3(0.0, -9.81, 0.0), Vec3(2.2, 0.0, 0.5))
    assert_true(sim.max_displacement_m > Float32(0.001), "Wind should displace guide strands")
    # Root j=0 stays pinned exactly to rest root
    assert_true((sim.positions[0] - sim.rest_world[0]).length() < Float32(1e-5))

    # Ribbon & hair card mesh expansion
    var ribbons = groom_curves_to_ribbon_mesh(g, sim.positions, bind.head_center, 2, False)
    var cards = groom_curves_to_ribbon_mesh(g, sim.positions, bind.head_center, 1, True)
    assert_true(ribbons.triangle_count() > cards.triangle_count() and cards.triangle_count() > 200)


def test_wardrobe_culling_capsules_and_glb_guard() raises:
    var demo = build_demo_dressed_character()
    ref body = demo[0]
    ref shirt = demo[1]

    # Conform shirt outside body -> zero remaining pokethroughs!
    var cres = conform_garment_to_body(body, shirt, Float32(0.005), 2)
    assert_true(cres[1].initial_penetrations > 0, "Demo shirt should start with real penetrations")
    assert_true(cres[1].ok and cres[1].remaining_penetrations == 0, "Conformed shirt must have 0 remaining penetrations")

    # Occluded under-garment body culling preserves protected zones while reducing torso triangles
    var cull = cull_occluded_body_faces(body, cres[0], Float32(0.04))
    assert_true(cull[1].ok)
    assert_true(cull[1].protected_vertices > 20)
    assert_true(cull[1].culled_triangles > 40, "Expected >40 occluded torso tris culled, got " + String(cull[1].culled_triangles))
    assert_true(cull[1].kept_triangles < cull[1].original_triangles)

    # Fit collision capsules + verify independent binary GLB conformance guard
    var model = NativeModel()
    model.meshes.append(cull[0].copy())
    var node = NativeNode()
    node.name = "CulledBody"
    node.mesh = 0
    model.nodes.append(node^)
    model.roots.append(0)

    var caps = fit_bone_collision_capsules(model)
    assert_true(len(caps) >= 3)

    var glb_bytes = encode_native_glb(model)
    var rep = validate_glb_character_conformance(glb_bytes, "crowd")
    assert_true(rep.ok and rep.budget_ok and rep.triangle_count == cull[1].kept_triangles)

    # Corrupted magic must fail conformance guard hard
    var bad = glb_bytes.copy()
    bad[0] = UInt8(0)
    assert_false(validate_glb_character_conformance(bad, "hero").ok)


def test_studio_mcp_char_e2e() raises:
    # 1. Verify #089 classification & role allowlists
    assert_false(studio2_tool_is_mutating("char.audit_glb"))
    assert_false(studio_mcp_tool_is_mutating("char.audit_glb"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "char.audit_glb"))
    assert_true(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, "char.fit_capsules"))

    var mut_tools = [
        String("char.groom_bind"),
        String("char.groom_sim"),
        String("char.wardrobe_conform"),
    ]
    for i in range(len(mut_tools)):
        var nm = mut_tools[i]
        assert_true(studio2_tool_is_mutating(nm))
        assert_true(studio_mcp_tool_is_mutating(nm))
        assert_false(role_allows_mcp_tool(ROLE_QA_PLAYTESTER, nm))
        assert_true(role_allows_mcp_tool(ROLE_SCENE_BUILDER, nm))

    # 2. Live McpServerV2 E2E across all 5 char.* tools
    var ws = "build/test_v24_char_mcp"
    _ = make_dirs(ws)
    var st = FlintStudioState(headless=True, project_root=ws)
    var srv = McpServerV2()
    srv.workspace_root = ws
    var assets = AssetServer()
    var pool = JobPool()

    _ = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"char_agent"}}}',
        st, assets, pool,
    )
    var list_resp = srv.handle_jsonrpc('{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}', st, assets, pool)
    assert_true(list_resp.find("char.groom_bind").or_else(-1) >= 0)
    assert_true(list_resp.find("char.wardrobe_conform").or_else(-1) >= 0)
    assert_true(list_resp.find("char.audit_glb").or_else(-1) >= 0)

    var r_bind = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"char.groom_bind","arguments":{"preset":"layered_wave","num_guides":48,"out_cbhair":"wave.cbhair","out_cbbind":"hero.cbbind","out_glb":"wave_hair.glb","spawn":true}}}',
        st, assets, pool,
    )
    assert_true(
        r_bind.find('"isError":false').or_else(-1) >= 0
        and r_bind.find('\\"wrote_cbhair\\":true').or_else(-1) >= 0
        and r_bind.find('\\"wrote_cbbind\\":true').or_else(-1) >= 0
        and r_bind.find('\\"wrote_glb\\":true').or_else(-1) >= 0,
        r_bind,
    )

    var r_sim = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"char.groom_sim","arguments":{"steps":8,"wind":[1.5,0.0,0.4],"out_glb":"wave_sim.glb"}}}',
        st, assets, pool,
    )
    assert_true(r_sim.find('"isError":false').or_else(-1) >= 0 and r_sim.find('\\"wrote_glb\\":true').or_else(-1) >= 0, r_sim)

    var r_ward = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"char.wardrobe_conform","arguments":{"offset_m":0.005,"cull_occluded":true,"out_garment_glb":"shirt_fit.glb","out_body_glb":"body_culled.glb","spawn":true}}}',
        st, assets, pool,
    )
    assert_true(
        r_ward.find('"isError":false').or_else(-1) >= 0
        and r_ward.find('\\"remaining_penetrations\\":0').or_else(-1) >= 0
        and r_ward.find('\\"wrote_garment_glb\\":true').or_else(-1) >= 0,
        r_ward,
    )

    # Verify MCP_GATE_MUTATING: read-only char.audit_glb & char.fit_capsules bypass gate; char.groom_sim trips gate!
    srv.gate_mode = MCP_GATE_MUTATING
    var r_aud = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"char.audit_glb","arguments":{"glb_path":"wave_sim.glb","role":"hero"}}}',
        st, assets, pool,
    )
    assert_true(r_aud.find("approval_required").or_else(-1) < 0 and r_aud.find('"isError":false').or_else(-1) >= 0 and r_aud.find('\\"budget_ok\\":true').or_else(-1) >= 0, r_aud)

    var r_cap = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"char.fit_capsules","arguments":{"glb_path":"body_culled.glb"}}}',
        st, assets, pool,
    )
    assert_true(r_cap.find("approval_required").or_else(-1) < 0 and r_cap.find('"isError":false').or_else(-1) >= 0, r_cap)

    var r_mut = srv.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"char.groom_sim","arguments":{"steps":4}}}',
        st, assets, pool,
    )
    assert_true(r_mut.find("approval_required").or_else(-1) >= 0, "char.groom_sim must trip gate: " + r_mut)

    # Confirm spawned entities have real rendered mesh_id > 0
    var real_meshes = 0
    for i in range(len(st.entities)):
        if st.entities[i].alive and st.entities[i].mesh_id > 0:
            real_meshes += 1
    assert_true(real_meshes >= 3, "Expected >=3 spawned character meshes, got " + String(real_meshes))


def main() raises:
    test_canonical_groom_binding_io_and_sim()
    test_wardrobe_culling_capsules_and_glb_guard()
    test_studio_mcp_char_e2e()
    print("[PASS] test_flint_v24_char_studio: all 3 Pure-Mojo Character Studio suites passed!")
