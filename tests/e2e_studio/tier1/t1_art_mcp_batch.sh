#!/usr/bin/env bash
# AREA: m0
# Tier 1 Feature Coverage: M4B Zero-Compile Art MCP v2, Batch Apply & Capture Viewport

set -uo pipefail

export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/e2e_helpers.sh
source "${SCRIPT_DIR}/../common/e2e_helpers.sh"

make_isolated_tmp "flint_t1_art_mcp_batch"
resolve_mojo_env || {
    fail_test "t1_art_mcp_toolchain" "resolve_mojo_env failed"
    print_summary_and_exit
}

resolve_bin "flint-studio" "studio" || {
    fail_test "t1_art_mcp_build_studio" "resolve_bin flint-studio failed"
    print_summary_and_exit
}
STUDIO_BIN="$RESOLVED_BIN"

# ---------------------------------------------------------------------------
# Case 1: Empty EOF stdin on --mcp-stdio must emit 0 stdout & 0 stderr bytes
# ---------------------------------------------------------------------------
test_mcp_stdio_eof_zero_bytes() {
    local ws="${TMPD}/eof_ws"
    local out_f="${TMPD}/eof.stdout"
    local err_f="${TMPD}/eof.stderr"
    mkdir -p "$ws"

    if ! (cd "$ws" && "$STUDIO_BIN" --mcp-stdio </dev/null >"$out_f" 2>"$err_f"); then
        fail_test "t1_art_mcp_eof_zero_bytes" "flint-studio --mcp-stdio </dev/null exited non-zero"
        return
    fi

    local out_sz err_sz
    out_sz=$(wc -c <"$out_f" | tr -d '[:space:]')
    err_sz=$(wc -c <"$err_f" | tr -d '[:space:]')
    if [[ "$out_sz" != "0" || "$err_sz" != "0" ]]; then
        fail_test "t1_art_mcp_eof_zero_bytes" "expected 0 stdout and 0 stderr bytes, got stdout=${out_sz} stderr=${err_sz}"
        return
    fi

    pass_test "t1_art_mcp_eof_zero_bytes"
}

# ---------------------------------------------------------------------------
# Case 2: Art MCP v2 tools, aliases, material/mesh/light/cam & capture diff
# ---------------------------------------------------------------------------
test_art_mcp_tools_and_capture_stdio() {
    local ws="${TMPD}/art_ws"
    local cap_base="${ws}/cap_base.png"
    local cap_rep="${ws}/cap_rep.png"
    local cap_art="${ws}/cap_art.png"
    mkdir -p "$ws"

    if ! PYTHONPATH="${SCRIPT_DIR}/../common" python3 -B - "$STUDIO_BIN" "$ws" "$cap_base" "$cap_rep" "$cap_art" <<'PY'
import sys
from mcp_client import McpStdioClient

bin_path, ws, cap_base, cap_rep, cap_art = sys.argv[1:6]
expected_art = {
    "scene.set_mood",
    "render.set_atmosphere",
    "procedural.create_mesh",
    "material.create_procedural",
    "light.spawn",
    "camera.set_view",
    "scene.batch_apply",
    "director.render_sequence",
}

with McpStdioClient([bin_path, "--mcp-stdio"], cwd=ws, framing="cl", allow_stderr=False) as client:
    client.initialize()
    client.notify_initialized()
    names = {t.get("name") for t in client.list_tools()}
    missing = sorted(expected_art - names)
    assert not missing, f"missing Art MCP tools: {missing!r}"

    invalid = client.call_tool_expect_error(
        "director.render_sequence", {"job": "missing.json", "output": "review", "frame": 0}
    )
    assert "existing JSON render job" in invalid["error"], invalid

    c0 = client.call_tool("render.capture_viewport", {"output_path": cap_base, "width": 320, "height": 180})
    assert c0.get("ok") is True, f"base capture failed: {c0!r}"

    c0_rep = client.call_tool(
        "render.capture_viewport",
        {"output_path": cap_rep, "width": 320, "height": 180, "reference_path": cap_base},
    )
    assert c0_rep.get("ok") is True and c0_rep.get("has_flip_diff") is True and float(c0_rep.get("flip_mean", 1.0)) <= 1e-6, f"repeat diff: {c0_rep!r}"

    assert client.call_tool("scene.set_mood", {"preset": "golden_hour"}).get("ok") is True
    assert client.call_tool("render.set_atmosphere", {"exposure": 1.25, "fog_density": 0.012}).get("ok") is True

    m1 = client.call_tool(
        "material.create_procedural",
        {"name": "StoneMat", "pattern": "weathered_stone", "color": [0.55, 0.52, 0.48]},
    )
    assert m1.get("ok") is True, f"material.create_procedural failed: {m1!r}"

    p1 = client.call_tool(
        "procedural.create_mesh",
        {"name": "HeroTorus", "shape": "torus_knot", "radius": 1.1, "position": [0, 1.4, 0], "material": "StoneMat"},
    )
    assert p1.get("ok") is True, f"procedural.create_mesh failed: {p1!r}"

    l1 = client.call_tool(
        "light.spawn",
        {"name": "ArtSpot", "light_type": "spot", "pos": [4, 5, 4], "target": [0, 1.4, 0], "intensity": 12.0},
    )
    assert l1.get("ok") is True, f"light.spawn failed: {l1!r}"

    v1 = client.call_tool(
        "camera.set_view",
        {"position": [0, 2.5, 5.5], "look_at": [0, 1.3, 0], "fov": 50.0},
    )
    assert v1.get("ok") is True, f"camera.set_view failed: {v1!r}"

    c1 = client.call_tool(
        "render.capture_viewport",
        {"output_path": cap_art, "width": 320, "height": 180, "reference_path": cap_base},
    )
    assert c1.get("ok") is True, f"art capture failed: {c1!r}"
    assert c1.get("has_flip_diff") is True and float(c1.get("flip_mean", 0.0)) > 0.01, f"expected visible viewport change, got {c1!r}"

    # Invalid mood should return an error without crashing session
    bad = client.call_tool_expect_error("scene.set_mood", {"mood": "no_such_mood"})
    assert bad.get("ok") is False, f"expected ok=False for bad mood: {bad!r}"
PY
    then
        fail_test "t1_art_mcp_tools_and_capture_stdio" "Art MCP stdio sequence failed"
        return
    fi

    validate_png_dims "$cap_base" 320 180 || {
        fail_test "t1_art_mcp_tools_and_capture_stdio" "invalid cap_base PNG"
        return
    }
    validate_png_dims "$cap_art" 320 180 || {
        fail_test "t1_art_mcp_tools_and_capture_stdio" "invalid cap_art PNG"
        return
    }

    pass_test "t1_art_mcp_tools_and_capture_stdio"
}

# ---------------------------------------------------------------------------
# Case 3: scene.batch_apply atomic rollback + 1-step undo/redo over NDJSON
# ---------------------------------------------------------------------------
test_batch_apply_rollback_and_single_undo_ndjson() {
    local ws="${TMPD}/batch_ws"
    local cap0="${ws}/b0.png"
    local cap_rb="${ws}/b_rb.png"
    local cap1="${ws}/b1.png"
    local cap_undo="${ws}/b_undo.png"
    local cap_redo="${ws}/b_redo.png"
    mkdir -p "$ws"

    if ! PYTHONPATH="${SCRIPT_DIR}/../common" python3 -B - "$STUDIO_BIN" "$ws" "$cap0" "$cap_rb" "$cap1" "$cap_undo" "$cap_redo" <<'PY'
import sys
from mcp_client import McpStdioClient

bin_path, ws, cap0, cap_rb, cap1, cap_undo, cap_redo = sys.argv[1:8]

with McpStdioClient([bin_path, "--mcp-stdio"], cwd=ws, framing="ndjson", allow_stderr=False) as client:
    client.initialize()
    client.notify_initialized()

    q0 = client.call_tool("ecs.query_entities", {})
    base_count = q0["count"]
    assert client.call_tool("render.capture_viewport", {"output_path": cap0, "width": 320, "height": 180}).get("ok") is True

    # Mid-batch failure must atomically roll back op 1 & op 2
    bad_batch = client.call_tool_expect_error(
        "scene.batch_apply",
        {
            "ops": [
                {"tool": "scene.set_mood", "arguments": {"mood": "neon_rain"}},
                {"tool": "procedural.create_mesh", "arguments": {"name": "ShouldRollback", "shape": "box"}},
                {"tool": "camera.set_view", "arguments": {"eye": [1, 1, 1], "target": [1, 1, 1]}},
            ]
        },
    )
    assert bad_batch.get("ok") is False, f"expected ok=False for failing batch: {bad_batch!r}"
    assert client.call_tool("ecs.query_entities", {})["count"] == base_count, "failed batch leaked entity"
    crb = client.call_tool(
        "render.capture_viewport",
        {"output_path": cap_rb, "width": 320, "height": 180, "reference_path": cap0},
    )
    assert crb.get("ok") is True and crb.get("has_flip_diff") is True and float(crb.get("flip_mean", 1.0)) <= 0.02, f"rollback changed capture: {crb!r}"

    # 6-op batch apply (uses 'commands' alias) creates 1 single undo transaction
    good_batch = client.call_tool(
        "scene.batch_apply",
        {
            "commands": [
                {"tool": "scene.set_mood", "arguments": {"mood": "neon_rain"}},
                {"tool": "render.set_atmosphere", "arguments": {"exposure": 1.3}},
                {"tool": "material.create_procedural", "arguments": {"name": "NeonGlow", "preset": "emissive", "emissive": [0.2, 4.5, 4.2]}},
                {"tool": "procedural.create_mesh", "arguments": {"name": "NeonMonolith", "shape": "box", "size": [1.6, 3.0, 1.6], "position": [0, 1.5, 0], "material": "NeonGlow"}},
                {"tool": "light.spawn", "arguments": {"name": "CyanFill", "kind": "point", "position": [-3, 3, 4], "color": [0.1, 0.9, 1.0], "intensity": 10.0}},
                {"tool": "camera.set_view", "arguments": {"eye": [0, 2.2, 6.0], "target": [0, 1.5, 0], "fov": 52.0}},
            ]
        },
    )
    assert good_batch.get("ok") is True, f"batch_apply failed: {good_batch!r}"
    q1 = client.call_tool("ecs.query_entities", {})
    names1 = {e["name"] for e in q1["entities"]}
    assert q1["count"] == base_count + 2 and "NeonMonolith" in names1 and "CyanFill" in names1, f"unexpected post-batch entities: {q1!r}"

    c1 = client.call_tool(
        "render.capture_viewport",
        {"output_path": cap1, "width": 320, "height": 180, "reference_path": cap0},
    )
    assert c1.get("ok") is True and c1.get("has_flip_diff") is True and float(c1.get("flip_mean", 0.0)) > 0.01, f"batch capture did not change: {c1!r}"

    # 1-step undo reverts entities + mood + atmosphere + camera
    u = client.call_tool("studio.undo_redo", {"action": "undo"})
    assert u.get("ok") is True, f"undo failed: {u!r}"
    assert client.call_tool("ecs.query_entities", {})["count"] == base_count

    cu = client.call_tool(
        "render.capture_viewport",
        {"output_path": cap_undo, "width": 320, "height": 180, "reference_path": cap0},
    )
    assert cu.get("ok") is True and cu.get("has_flip_diff") is True and float(cu.get("flip_mean", 1.0)) <= 0.05, f"1-step undo failed to revert viewport: {cu!r}"

    # 1-step redo restores everything
    r = client.call_tool("studio.undo_redo", {"action": "redo"})
    assert r.get("ok") is True, f"redo failed: {r!r}"
    assert client.call_tool("ecs.query_entities", {})["count"] == base_count + 2

    cr = client.call_tool(
        "render.capture_viewport",
        {"output_path": cap_redo, "width": 320, "height": 180, "reference_path": cap1},
    )
    assert cr.get("ok") is True and cr.get("has_flip_diff") is True and float(cr.get("flip_mean", 1.0)) <= 0.05, f"1-step redo failed to restore viewport: {cr!r}"
PY
    then
        fail_test "t1_batch_apply_rollback_and_single_undo_ndjson" "batch_apply rollback or undo/redo failed"
        return
    fi

    validate_png_dims "$cap1" 320 180 || {
        fail_test "t1_batch_apply_rollback_and_single_undo_ndjson" "invalid b1 PNG"
        return
    }
    validate_png_dims "$cap_undo" 320 180 || {
        fail_test "t1_batch_apply_rollback_and_single_undo_ndjson" "invalid b_undo PNG"
        return
    }

    pass_test "t1_batch_apply_rollback_and_single_undo_ndjson"
}

test_mcp_stdio_eof_zero_bytes
test_art_mcp_tools_and_capture_stdio
test_batch_apply_rollback_and_single_undo_ndjson

print_summary_and_exit
