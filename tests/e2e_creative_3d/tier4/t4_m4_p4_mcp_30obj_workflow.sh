#!/usr/bin/env bash
# PHASES: m1,m2,m3,m4
# Tier 4 Scenario 4: Phase 4 Exit — Automated Studio Art MCP v2 30+ object compose, capture, critique & refine <60s

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT
export PYTHONDONTWRITEBYTECODE=1

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t4_m4_mcp"

if ! resolve_mojo_env; then
    record_case_fail "t4_m4_mcp_art_tools_registered" "resolve_mojo_env failed"
    record_case_fail "t4_m4_mcp_batch_apply_30obj_compose" "toolchain unavailable"
    record_case_fail "t4_m4_mcp_capture_critique_refine_diff" "toolchain unavailable"
    record_case_fail "t4_m4_mcp_workflow_under_60s" "toolchain unavailable"
    print_creative_summary
fi

if ! resolve_bin "flint-studio" "studio"; then
    record_case_fail "t4_m4_mcp_art_tools_registered" "resolve_bin flint-studio failed"
    record_case_fail "t4_m4_mcp_batch_apply_30obj_compose" "flint-studio binary unavailable"
    record_case_fail "t4_m4_mcp_capture_critique_refine_diff" "flint-studio binary unavailable"
    record_case_fail "t4_m4_mcp_workflow_under_60s" "flint-studio binary unavailable"
    print_creative_summary
fi

STUDIO_BIN="$RESOLVED_BIN"
PROJ_DIR="${TMPD}/mcp_30obj_proj"
mkdir -p "${PROJ_DIR}/assets" "${PROJ_DIR}/scenes" "${PROJ_DIR}/build" "${PROJ_DIR}/shots"

cat >"${PROJ_DIR}/flint.toml" <<'TOML'
[project]
name = "t4_m4_mcp_30obj_proj"
entry_scene = "scenes/main.flscn"
TOML

cat >"${PROJ_DIR}/scenes/main.flscn" <<'JSON'
{"format":"flscn","version":2,"name":"ArtMcp30Obj","entities":[]}
JSON

RESULTS_TSV="${TMPD}/mcp_30obj_results.tsv"

PY_RC=0
PYTHONPATH="${MCP_CLIENT_DIR}${PYTHONPATH:+:$PYTHONPATH}" python3 -B - \
    "$STUDIO_BIN" \
    "$PROJ_DIR" \
    "${CREATIVE_COMMON_DIR}/png_inspect.py" \
    "$RESULTS_TSV" <<'PY' || PY_RC=$?
import json
import os
import subprocess
import sys
import time

from mcp_client import MCP_E2E_PROTOCOL, McpStdioClient

studio_bin, proj_dir, png_inspect_py, out_tsv = sys.argv[1:5]

CASE_ORDER = [
    "t4_m4_mcp_art_tools_registered",
    "t4_m4_mcp_batch_apply_30obj_compose",
    "t4_m4_mcp_capture_critique_refine_diff",
    "t4_m4_mcp_workflow_under_60s",
]

ART_TOOLS = [
    "scene.set_mood",
    "render.set_atmosphere",
    "procedural.create_mesh",
    "material.create_procedural",
    "light.spawn",
    "camera.set_view",
    "scene.batch_apply",
]

results: dict[str, tuple[bool, str]] = {}


def record(name: str, ok: bool, reason: str = "") -> None:
    results[name] = (ok, reason)


def pick_arg(props: dict, candidates: list[str], default: str) -> str:
    for c in candidates:
        if c in props:
            return c
    return default


def run_png_inspect(args: list[str]) -> tuple[bool, dict]:
    proc = subprocess.run(
        [sys.executable, "-B", png_inspect_py, *args, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    payload: dict = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                pass
    return (proc.returncode == 0 and payload.get("ok") is True, payload)


def resolve_captured_path(output_path: str) -> str:
    if os.path.isabs(output_path):
        return output_path
    return os.path.join(proj_dir, output_path)


workflow_t0 = time.monotonic()

try:
    with McpStdioClient(
        [studio_bin, "--project", proj_dir, "--mcp-stdio"],
        cwd=proj_dir,
        framing="cl",
        timeout=30.0,
        allow_stderr=False,
    ) as client:
        init_res = client.initialize(protocol_version=MCP_E2E_PROTOCOL)
        if init_res.get("protocolVersion") != MCP_E2E_PROTOCOL:
            raise AssertionError(f"Unexpected protocolVersion: {init_res!r}")
        client.notify_initialized()

        tools = client.list_tools()
        tool_map: dict[str, dict] = {}
        for t in tools:
            if isinstance(t, dict) and "name" in t:
                tool_map[t["name"]] = t.get("inputSchema", {})

        missing = [name for name in [*ART_TOOLS, "render.capture_viewport"] if name not in tool_map]
        if missing:
            msg = f"Phase 4 Art MCP v2 tool(s) pending M4: {', '.join(missing)}"
            record("t4_m4_mcp_art_tools_registered", False, msg)
            record("t4_m4_mcp_batch_apply_30obj_compose", False, msg)
            record("t4_m4_mcp_capture_critique_refine_diff", False, msg)
            record("t4_m4_mcp_workflow_under_60s", False, msg)
        else:
            record("t4_m4_mcp_art_tools_registered", True)

            # Query initial entity baseline
            q_before = client.call_tool("ecs.query_entities", {})
            before_count = len(q_before.get("entities", []))

            # Build 30+ object scene in a single atomic scene.batch_apply transaction
            batch_schema = tool_map["scene.batch_apply"].get("properties", {})
            ops_key = pick_arg(batch_schema, ["operations", "ops", "steps", "commands", "actions", "calls"], "operations")
            mesh_schema = tool_map["procedural.create_mesh"].get("properties", {})
            mat_schema = tool_map["material.create_procedural"].get("properties", {})
            light_schema = tool_map["light.spawn"].get("properties", {})
            mood_schema = tool_map["scene.set_mood"].get("properties", {})
            atmo_schema = tool_map["render.set_atmosphere"].get("properties", {})
            cam_schema = tool_map["camera.set_view"].get("properties", {})

            mood_key = pick_arg(mood_schema, ["mood", "preset", "name"], "mood")
            fog_key = pick_arg(atmo_schema, ["fog_density", "density", "fog"], "fog_density")
            elev_key = pick_arg(atmo_schema, ["sun_elevation", "sun_elevation_deg", "elevation"], "sun_elevation")
            eye_key = pick_arg(cam_schema, ["eye", "position", "pos"], "eye")
            tgt_key = pick_arg(cam_schema, ["target", "look_at", "center"], "target")

            ops: list[dict] = []
            ops.append({"tool": "scene.set_mood", "arguments": {mood_key: "golden_hour"}})
            ops.append({"tool": "render.set_atmosphere", "arguments": {fog_key: 0.025, elev_key: 22.0}})

            mat_names = ["mat_stone", "mat_wood", "mat_gold", "mat_glass", "mat_glow"]
            mat_presets = ["weathered_stone", "wood", "brushed_metal", "frosted_glass", "emissive"]
            for m_name, m_preset in zip(mat_names, mat_presets):
                m_args = {
                    pick_arg(mat_schema, ["name", "id", "material_name"], "name"): m_name,
                    pick_arg(mat_schema, ["preset", "pattern", "kind", "type"], "preset"): m_preset,
                }
                ops.append({"tool": "material.create_procedural", "arguments": m_args})

            # 32 procedural objects arranged in a plaza grid + focal monument
            shape_list = ["box", "cylinder", "sphere", "icosahedron", "torus", "cone"]
            for idx in range(32):
                row = idx // 8
                col = idx % 8
                px = (col - 3.5) * 1.8
                pz = (row - 1.5) * 2.2
                py = 0.5 + 0.25 * (idx % 3)
                shape = shape_list[idx % len(shape_list)]
                c_args = {
                    pick_arg(mesh_schema, ["name", "entity_name"], "name"): f"ArtProp_{idx:02d}",
                    pick_arg(mesh_schema, ["shape", "primitive", "preset", "kind", "type"], "shape"): shape,
                    pick_arg(mesh_schema, ["position", "pos"], "position"): [px, py, pz],
                    pick_arg(mesh_schema, ["material", "material_name"], "material"): mat_names[idx % len(mat_names)],
                }
                ops.append({"tool": "procedural.create_mesh", "arguments": c_args})

            ops.append({
                "tool": "light.spawn",
                "arguments": {
                    pick_arg(light_schema, ["kind", "type", "light_type"], "kind"): "point",
                    pick_arg(light_schema, ["position", "pos"], "position"): [0.0, 4.5, 0.0],
                    "color": [1.0, 0.72, 0.38],
                    "intensity": 18.0,
                    "radius": 18.0,
                },
            })
            ops.append({
                "tool": "camera.set_view",
                "arguments": {
                    eye_key: [10.0, 6.2, 12.0],
                    tgt_key: [0.0, 0.8, 0.0],
                },
            })

            compose_ok = False
            shot_initial_rel = "build/shot_initial.png"
            shot_refined_rel = "build/shot_refined.png"
            shot_initial_abs = resolve_captured_path(shot_initial_rel)
            shot_refined_abs = resolve_captured_path(shot_refined_rel)

            try:
                batch_sc = client.call_tool("scene.batch_apply", {ops_key: ops}, timeout=30.0)
                if batch_sc.get("ok") is not True:
                    raise AssertionError(f"scene.batch_apply failed: {batch_sc!r}")

                q_after = client.call_tool("ecs.query_entities", {})
                after_count = len(q_after.get("entities", []))
                if after_count - before_count < 30:
                    raise AssertionError(
                        f"Expected >=30 new entities from scene.batch_apply, got {after_count - before_count} "
                        f"(before={before_count}, after={after_count})"
                    )

                # Single-step undo/redo atomicity check across the 30+ entity batch
                _ = client.call_tool("studio.undo_redo", {"action": "undo"})
                q_undone = client.call_tool("ecs.query_entities", {})
                undone_count = len(q_undone.get("entities", []))
                if undone_count != before_count:
                    raise AssertionError(
                        f"Single-step undo did not revert entire batch atomically: "
                        f"expected {before_count}, got {undone_count}"
                    )

                _ = client.call_tool("studio.undo_redo", {"action": "redo"})
                q_redone = client.call_tool("ecs.query_entities", {})
                redone_count = len(q_redone.get("entities", []))
                if redone_count != after_count:
                    raise AssertionError(
                        f"Single-step redo did not restore entire batch atomically: "
                        f"expected {after_count}, got {redone_count}"
                    )

                compose_ok = True
                record("t4_m4_mcp_batch_apply_30obj_compose", True)
            except Exception as exc:
                record("t4_m4_mcp_batch_apply_30obj_compose", False, str(exc))

            if not compose_ok:
                record("t4_m4_mcp_capture_critique_refine_diff", False, "skipped due to batch_apply failure")
                record("t4_m4_mcp_workflow_under_60s", False, "compose failed")
            else:
                capture_ok = False
                try:
                    cap1 = client.call_tool(
                        "render.capture_viewport",
                        {"output_path": shot_initial_rel, "width": 640, "height": 360},
                        timeout=30.0,
                    )
                    out1 = resolve_captured_path(cap1.get("output_path", shot_initial_rel))
                    ok1, info1 = run_png_inspect(["check-nonblank", out1, "160", "90", "8", "--min-variance", "1.0"])
                    if not ok1:
                        raise AssertionError(f"Initial capture PNG failed non-blank check ({out1}): {info1!r}")

                    # Critique & refine: shift mood, add rim light, spawn focal spire, move camera closer
                    _ = client.call_tool("scene.set_mood", {mood_key: "neon_rain"})
                    _ = client.call_tool(
                        "render.set_atmosphere",
                        {fog_key: 0.045, elev_key: 12.0},
                    )
                    _ = client.call_tool(
                        "light.spawn",
                        {
                            pick_arg(light_schema, ["kind", "type", "light_type"], "kind"): "point",
                            pick_arg(light_schema, ["position", "pos"], "position"): [-3.0, 3.0, 4.0],
                            "color": [0.25, 0.85, 1.0],
                            "intensity": 28.0,
                            "radius": 14.0,
                        },
                    )
                    _ = client.call_tool(
                        "procedural.create_mesh",
                        {
                            pick_arg(mesh_schema, ["name", "entity_name"], "name"): "RefinedFocalSpire",
                            pick_arg(mesh_schema, ["shape", "primitive", "preset", "kind", "type"], "shape"): "torus_knot",
                            pick_arg(mesh_schema, ["position", "pos"], "position"): [0.0, 2.2, 0.0],
                            pick_arg(mesh_schema, ["material", "material_name"], "material"): "mat_glow",
                        },
                    )
                    _ = client.call_tool(
                        "camera.set_view",
                        {eye_key: [5.5, 3.8, 7.5], tgt_key: [0.0, 1.2, 0.0]},
                    )

                    cap2 = client.call_tool(
                        "render.capture_viewport",
                        {
                            "output_path": shot_refined_rel,
                            "reference_path": shot_initial_rel,
                            "width": 640,
                            "height": 360,
                        },
                        timeout=30.0,
                    )
                    out2 = resolve_captured_path(cap2.get("output_path", shot_refined_rel))
                    ok2, info2 = run_png_inspect(["check-nonblank", out2, "160", "90", "8", "--min-variance", "1.0"])
                    if not ok2:
                        raise AssertionError(f"Refined capture PNG failed non-blank check ({out2}): {info2!r}")

                    if cap2.get("has_flip_diff") is not True or float(cap2.get("flip_mean", 0.0)) <= 0.0:
                        raise AssertionError(
                            f"Expected has_flip_diff=True and flip_mean>0 from render.capture_viewport, got {cap2!r}"
                        )

                    diff_ok, diff_info = run_png_inspect(["check-diff", out1, out2, "0.02"])
                    if not diff_ok:
                        raise AssertionError(f"Initial vs refined PNG diff too small: {diff_info!r}")

                    capture_ok = True
                    record("t4_m4_mcp_capture_critique_refine_diff", True)
                except Exception as exc:
                    record("t4_m4_mcp_capture_critique_refine_diff", False, str(exc))

                elapsed_s = time.monotonic() - workflow_t0
                if capture_ok and elapsed_s < 60.0:
                    record("t4_m4_mcp_workflow_under_60s", True)
                elif elapsed_s >= 60.0:
                    record("t4_m4_mcp_workflow_under_60s", False, f"elapsed {elapsed_s:.2f}s >= 60.0s")
                else:
                    record("t4_m4_mcp_workflow_under_60s", False, "capture/refine did not pass")
except Exception as exc:
    err = f"MCP stdio session failed: {exc}"
    for cname in CASE_ORDER:
        if cname not in results:
            results[cname] = (False, err)

with open(out_tsv, "w", encoding="utf-8") as f:
    for cname in CASE_ORDER:
        ok, reason = results.get(cname, (False, "case not executed"))
        clean_reason = reason.replace("\t", " ").replace("\n", " ")
        f.write(f"{cname}\t{'1' if ok else '0'}\t{clean_reason}\n")
PY

if [[ -f "$RESULTS_TSV" ]]; then
    while IFS=$'\t' read -r cname cok creason; do
        [[ -z "$cname" ]] && continue
        if [[ "$cok" == "1" ]]; then
            record_case_pass "$cname"
        else
            record_case_fail "$cname" "$creason"
        fi
    done < "$RESULTS_TSV"
else
    for cname in \
        "t4_m4_mcp_art_tools_registered" \
        "t4_m4_mcp_batch_apply_30obj_compose" \
        "t4_m4_mcp_capture_critique_refine_diff" \
        "t4_m4_mcp_workflow_under_60s"; do
        record_case_fail "$cname" "python MCP harness failed (rc=${PY_RC}) before writing results TSV"
    done
fi

print_creative_summary
