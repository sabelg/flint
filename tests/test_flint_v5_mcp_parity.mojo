"""Flint v5 MCP Tool Catalog Parity, Mutating Gate & CSPRNG Session Auth Regression Suite.

Verifies:
1. `_mcp_tools_list_json(False)` and `_mcp_tools_list_json(True)` parse as valid JSON,
   advertise identical unique tool lists with valid `inputSchema` (and `outputSchema` when
   `structured=True`), and advertise all 15 recently added MCP tools.
2. `mcp_tool_is_mutating` accurately classifies read-only vs mutating/file-writing tools
   across all 15 recently added tools, core baseline tools, and fail-closed unknown tools.
3. `McpSessionAuth(seed_entropy=0)` generates distinct 32-byte CSPRNG session tokens across
   instances (never fixed-seed `0` and never identical across independent sessions).
"""
from std.collections import List
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.json import JsonDocument, parse_json
from flint.devtools.mcp_auth import (
    MCP_AUTH_ERR_BAD_SIGNATURE,
    McpSessionAuth,
    generate_session_token,
    sign_mcp_envelope,
    verify_mcp_envelope,
)
from flint.devtools.mcp_transport import _mcp_tools_list_json, mcp_tool_is_mutating


def _parse_json_str(raw_json: String) -> JsonDocument:
    var buf = List[UInt8](capacity=raw_json.byte_length())
    for b in raw_json.as_bytes():
        buf.append(b)
    return parse_json(buf)


def _bytes_equal(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _is_all_zero(data: List[UInt8]) -> Bool:
    for i in range(len(data)):
        if data[i] != 0:
            return False
    return True


def _contains_str(items: List[String], needle: String) -> Bool:
    for i in range(len(items)):
        if items[i] == needle:
            return True
    return False


def _validate_and_collect_tools(
    doc: JsonDocument, require_output_schema: Bool
) raises -> List[String]:
    assert_true(doc.valid)
    assert_true(doc.root >= 0)
    assert_equal(doc.nodes[doc.root].kind, 5)  # JSON object

    var tools_node = doc.object_get(doc.root, "tools")
    assert_true(tools_node >= 0)
    assert_equal(doc.nodes[tools_node].kind, 4)  # JSON array

    var count = doc.array_size(tools_node)
    assert_true(count >= 15)

    var names = List[String](capacity=count)
    for i in range(count):
        var entry = doc.at(tools_node, i)
        assert_true(entry >= 0)
        assert_equal(doc.nodes[entry].kind, 5)

        var name_node = doc.object_get(entry, "name")
        assert_true(name_node >= 0)
        assert_equal(doc.nodes[name_node].kind, 3)
        var tool_name = doc.text(name_node, "")
        assert_true(tool_name.byte_length() > 0)
        assert_false(_contains_str(names, tool_name))

        var desc_node = doc.object_get(entry, "description")
        assert_true(desc_node >= 0)
        assert_equal(doc.nodes[desc_node].kind, 3)
        assert_true(doc.text(desc_node, "").byte_length() > 0)

        var input_schema = doc.object_get(entry, "inputSchema")
        assert_true(input_schema >= 0)
        assert_equal(doc.nodes[input_schema].kind, 5)
        var in_type = doc.object_get(input_schema, "type")
        assert_true(in_type >= 0)
        assert_equal(doc.text(in_type, ""), "object")

        var output_schema = doc.object_get(entry, "outputSchema")
        if require_output_schema:
            assert_true(output_schema >= 0)
            assert_equal(doc.nodes[output_schema].kind, 5)
            var out_type = doc.object_get(output_schema, "type")
            assert_true(out_type >= 0)
            assert_equal(doc.text(out_type, ""), "object")
        else:
            assert_equal(output_schema, -1)

        names.append(tool_name^)

    return names^


def test_mcp_tools_list_json_and_15_tools_parity() raises:
    var plain_json = _mcp_tools_list_json(False)
    var structured_json = _mcp_tools_list_json(True)

    var plain_doc = _parse_json_str(plain_json)
    var structured_doc = _parse_json_str(structured_json)

    var plain_names = _validate_and_collect_tools(plain_doc, require_output_schema=False)
    var structured_names = _validate_and_collect_tools(structured_doc, require_output_schema=True)

    assert_equal(len(plain_names), len(structured_names))
    for i in range(len(plain_names)):
        assert_equal(plain_names[i], structured_names[i])

    var expected_new_tools = List[String]()
    expected_new_tools.append("character.refine_and_qa")
    expected_new_tools.append("vfx.compile_and_eval")
    expected_new_tools.append("procedural.study_bake_and_qa")
    expected_new_tools.append("studio.build_explainer_and_qa")
    expected_new_tools.append("cad.build_and_export_step")
    expected_new_tools.append("anim.rig_pipe_eval")
    expected_new_tools.append("ai.verify_and_arena_env")
    expected_new_tools.append("mesh.analyze_and_repair")
    expected_new_tools.append("studio.expert_prompt")
    expected_new_tools.append("pbr.atlas_search")
    expected_new_tools.append("pbr.synth_weather_blend")
    expected_new_tools.append("mesh.benchmark_compare")
    expected_new_tools.append("cad.dxf_diff_and_html")
    expected_new_tools.append("cad.dxf_to_brep")
    expected_new_tools.append("studio.render_programmatic_video")
    expected_new_tools.append("assets.build_virtual_mesh")
    expected_new_tools.append("studio.render_product_reel")
    expected_new_tools.append("scene.import_sfm_poses")
    expected_new_tools.append("cad.plan_and_validate")
    expected_new_tools.append("render.bake_octa_impostor")
    expected_new_tools.append("scene.build_city_world")

    assert_equal(len(expected_new_tools), 21)
    for i in range(len(expected_new_tools)):
        var tool = expected_new_tools[i]
        assert_true(_contains_str(plain_names, tool))
        assert_true(_contains_str(structured_names, tool))


def test_mcp_tool_mutating_flags() raises:
    # Read-only tools among the 15 recently added tools
    assert_false(mcp_tool_is_mutating("studio.expert_prompt"))
    assert_false(mcp_tool_is_mutating("pbr.atlas_search"))
    assert_false(mcp_tool_is_mutating("mesh.benchmark_compare"))

    # Mutating / file-writing / stateful tools among the 15 recently added tools
    assert_true(mcp_tool_is_mutating("character.refine_and_qa"))
    assert_true(mcp_tool_is_mutating("vfx.compile_and_eval"))
    assert_true(mcp_tool_is_mutating("procedural.study_bake_and_qa"))
    assert_true(mcp_tool_is_mutating("studio.build_explainer_and_qa"))
    assert_true(mcp_tool_is_mutating("cad.build_and_export_step"))
    assert_true(mcp_tool_is_mutating("anim.rig_pipe_eval"))
    assert_true(mcp_tool_is_mutating("ai.verify_and_arena_env"))
    assert_true(mcp_tool_is_mutating("mesh.analyze_and_repair"))
    assert_true(mcp_tool_is_mutating("pbr.synth_weather_blend"))
    assert_true(mcp_tool_is_mutating("cad.dxf_diff_and_html"))
    assert_true(mcp_tool_is_mutating("cad.dxf_to_brep"))
    assert_true(mcp_tool_is_mutating("studio.render_programmatic_video"))
    assert_true(mcp_tool_is_mutating("assets.build_virtual_mesh"))
    assert_true(mcp_tool_is_mutating("studio.render_product_reel"))
    assert_true(mcp_tool_is_mutating("scene.import_sfm_poses"))
    assert_true(mcp_tool_is_mutating("cad.plan_and_validate"))
    assert_true(mcp_tool_is_mutating("render.bake_octa_impostor"))
    assert_true(mcp_tool_is_mutating("scene.build_city_world"))

    # Core baseline sanity checks + fail-closed default for unknown tools
    assert_false(mcp_tool_is_mutating("ecs.query_entities"))
    assert_false(mcp_tool_is_mutating("scene.inspect_semantic"))
    assert_false(mcp_tool_is_mutating("asset.list"))
    assert_true(mcp_tool_is_mutating("ecs.spawn_entity"))
    assert_true(mcp_tool_is_mutating("scene.save"))
    assert_true(mcp_tool_is_mutating("code.build_hot_reload"))
    assert_true(mcp_tool_is_mutating("unregistered.future_tool"))


def test_mcp_session_auth_csprng_tokens() raises:
    var sess_a = McpSessionAuth(seed_entropy=0)
    var sess_b = McpSessionAuth(seed_entropy=0)
    var sess_c = McpSessionAuth()

    assert_equal(len(sess_a.secret), 32)
    assert_equal(len(sess_b.secret), 32)
    assert_equal(len(sess_c.secret), 32)

    assert_false(_is_all_zero(sess_a.secret))
    assert_false(_is_all_zero(sess_b.secret))
    assert_false(_is_all_zero(sess_c.secret))

    # Independent seed_entropy=0 instances must draw distinct OS CSPRNG secrets
    assert_false(_bytes_equal(sess_a.secret, sess_b.secret))
    assert_false(_bytes_equal(sess_a.secret, sess_c.secret))
    assert_false(_bytes_equal(sess_b.secret, sess_c.secret))

    # Must not collapse to the deterministic seed=0 derivation
    var fixed_zero = generate_session_token(0)
    assert_false(_bytes_equal(sess_a.secret, fixed_zero))
    assert_false(_bytes_equal(sess_b.secret, fixed_zero))

    # Cross-session verification must fail while cloned peer succeeds
    var payload = String('{"tool":"pbr.atlas_search","query":"brushed_steel"}')
    var env = sign_mcp_envelope(sess_a, payload)

    var peer_a = sess_a.clone_peer()
    var ok_res = verify_mcp_envelope(peer_a, env)
    assert_true(ok_res.ok)
    assert_equal(ok_res.seq, UInt64(1))
    assert_equal(ok_res.payload, payload)

    var cross_res = verify_mcp_envelope(sess_b, env)
    assert_false(cross_res.ok)
    assert_equal(cross_res.error_code, MCP_AUTH_ERR_BAD_SIGNATURE)


def main() raises:
    test_mcp_tools_list_json_and_15_tools_parity()
    print("[PASS] test_mcp_tools_list_json_and_15_tools_parity")
    test_mcp_tool_mutating_flags()
    print("[PASS] test_mcp_tool_mutating_flags")
    test_mcp_session_auth_csprng_tokens()
    print("[PASS] test_mcp_session_auth_csprng_tokens")
    print("ALL MCP PARITY TESTS PASSED (3/3)")
