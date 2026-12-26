#!/usr/bin/env bash
# PHASES: m1,m2,m3,m4,m5
# Tier 4 Scenario 12: AI copilot workflow verifying `FLINT_ART_RECIPES.md`,
# `agent_launch.mojo`, Art MCP v2 tools (`scene.batch_apply`, etc.), `studio.undo_redo`,
# `scene.save` / `scene.load`, and `render.capture_viewport` visual consistency.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t4_m5_copilot"

# Case 1: docs/FLINT_ART_RECIPES.md exists, is non-empty, and documents Creative 3D stack
RECIPES_DOC="${ROOT}/docs/FLINT_ART_RECIPES.md"
if [[ -s "$RECIPES_DOC" ]]; then
    if PYTHONDONTWRITEBYTECODE=1 python3 -B - "$RECIPES_DOC" <<'PY'
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    txt = f.read()
checks = [
    ("Stage3D or flint.sketch", ("Stage3D" in txt or "flint.sketch" in txt)),
    ("TexCanvas or mat_*", ("TexCanvas" in txt or "mat_pbr" in txt or "mat_toon" in txt)),
    ("SurfaceShader", ("SurfaceShader" in txt)),
    ("Art MCP tools", any(t in txt for t in ("scene.batch_apply", "scene.set_mood", "procedural.create_mesh"))),
]
missing = [label for label, ok in checks if not ok]
if missing:
    print("missing cookbook sections: " + ", ".join(missing))
    sys.exit(1)
PY
    then
        record_case_pass "copilot_art_recipes_doc"
    else
        record_case_fail "copilot_art_recipes_doc" \
            "docs/FLINT_ART_RECIPES.md missing Stage3D/TexCanvas/SurfaceShader/Art MCP documentation"
    fi
else
    record_case_fail "copilot_art_recipes_doc" \
        "missing or empty docs/FLINT_ART_RECIPES.md"
fi

# Case 2: src/flint/studio/agent_launch.mojo references FLINT_ART_RECIPES.md, flint.sketch/Stage3D, and Art MCP tools
AGENT_LAUNCH="${ROOT}/src/flint/studio/agent_launch.mojo"
if [[ -s "$AGENT_LAUNCH" ]]; then
    if PYTHONDONTWRITEBYTECODE=1 python3 -B - "$AGENT_LAUNCH" <<'PY'
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    raw_lines = f.read().splitlines()
code_lines = []
for line in raw_lines:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        continue
    code_lines.append(line)
txt = "\n".join(code_lines)
checks = [
    ("FLINT_ART_RECIPES.md", ("FLINT_ART_RECIPES.md" in txt)),
    ("flint.sketch or Stage3D", ("flint.sketch" in txt or "Stage3D" in txt)),
    ("Art MCP tools (scene.batch_apply/scene.set_mood)", ("scene.batch_apply" in txt and "scene.set_mood" in txt)),
]
missing = [label for label, ok in checks if not ok]
if missing:
    print("missing agent_launch references: " + ", ".join(missing))
    sys.exit(1)
PY
    then
        record_case_pass "copilot_agent_launch_references"
    else
        record_case_fail "copilot_agent_launch_references" \
            "src/flint/studio/agent_launch.mojo missing FLINT_ART_RECIPES.md, flint.sketch/Stage3D, or Art MCP tool references"
    fi
else
    record_case_fail "copilot_agent_launch_references" \
        "missing src/flint/studio/agent_launch.mojo"
fi

# Resolve or build flint-studio binary
if ! resolve_bin "flint-studio" "studio"; then
    for cname in \
        "copilot_mcp_tools_list" \
        "copilot_batch_apply_and_capture" \
        "copilot_undo_redo_roundtrip" \
        "copilot_scene_save_load_roundtrip"; do
        record_case_fail "$cname" "failed to resolve or build flint-studio"
    done
    print_creative_summary
fi
STUDIO_BIN="$RESOLVED_BIN"

PROJ_DIR="${TMPD}/copilot_proj"
mkdir -p "${PROJ_DIR}/assets" "${PROJ_DIR}/scenes" "${PROJ_DIR}/captures"

cat >"${PROJ_DIR}/flint.toml" <<'TOML'
[project]
name = "copilot_roundtrip"
entry_scene = "scenes/main.flscn"
TOML

cat >"${PROJ_DIR}/scenes/main.flscn" <<'JSON'
{"format":"flscn","version":2,"name":"CopilotMain","entities":[]}
JSON

RESULTS_JSON="${TMPD}/copilot_mcp_results.json"
PNG_INSPECT="${CREATIVE_COMMON_DIR}/png_inspect.py"

set +e
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${MCP_CLIENT_DIR}" python3 -B - \
    "$STUDIO_BIN" "$PROJ_DIR" "$PNG_INSPECT" "$RESULTS_JSON" <<'PY'
import json
import os
import subprocess
import sys
from mcp_client import MCP_E2E_PROTOCOL, McpStdioClient

assert MCP_E2E_PROTOCOL == "2025-06-18"
studio_bin, proj_dir, png_inspect_py, results_path = sys.argv[1:5]
MCP_CASE_ORDER = [
    "copilot_mcp_tools_list",
    "copilot_batch_apply_and_capture",
    "copilot_undo_redo_roundtrip",
    "copilot_scene_save_load_roundtrip",
]
results_map: dict[str, tuple[bool, str]] = {}


def record(name: str, ok: bool, reason: str = "") -> None:
    results_map[name] = (ok, reason)


def pick_prop(tool_schema: dict, candidates: list[str], default: str) -> str:
    props = tool_schema.get("inputSchema", {}).get("properties", {})
    if isinstance(props, dict):
        for c in candidates:
            if c in props:
                return c
    return default


def run_png_nonblank(png_path: str) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            png_inspect_py,
            "check-nonblank",
            png_path,
            "64",
            "64",
            "4",
            "--ignore-alpha",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"PNG non-blank check failed for {png_path}: {proc.stdout.strip()} {proc.stderr.strip()}"
        )


def run_png_diff(png_a: str, png_b: str, min_diff_frac: float) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            png_inspect_py,
            "check-diff",
            png_a,
            png_b,
            str(min_diff_frac),
            "--tolerance",
            "4",
            "--ignore-alpha",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    raw = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
    data = json.loads(raw)
    if proc.returncode != 0 or not data.get("ok"):
        raise AssertionError(
            f"PNG diff check failed ({png_a} vs {png_b}): {proc.stdout.strip()} {proc.stderr.strip()}"
        )
    return data


def assert_png_matches(png_a: str, png_b: str, max_diff_frac: float = 0.02) -> None:
    data = run_png_diff(png_a, png_b, 0.0)
    diff_frac = float(data.get("diff_frac", 1.0))
    if diff_frac > max_diff_frac:
        raise AssertionError(
            f"PNG mismatch {png_a} vs {png_b}: diff_frac={diff_frac:.6f} > {max_diff_frac}"
        )


required_tools = [
    "scene.batch_apply",
    "scene.set_mood",
    "render.set_atmosphere",
    "procedural.create_mesh",
    "material.create_procedural",
    "light.spawn",
    "camera.set_view",
    "render.capture_viewport",
    "studio.undo_redo",
    "scene.save",
    "scene.load",
    "ecs.query_entities",
]

tools_by_name: dict[str, dict] = {}
body_done = False
session_clean_closed = False
try:
    with McpStdioClient(
        [studio_bin, "--project", proj_dir, "--mcp-stdio"],
        cwd=proj_dir,
        framing="cl",
        allow_stderr=False,
    ) as client:
        init = client.initialize(protocol_version="2025-06-18")
        if init.get("protocolVersion") != "2025-06-18":
            raise AssertionError(f"unexpected protocolVersion: {init!r}")
        client.notify_initialized()

        listed = client.list_tools()
        for t in listed:
            if isinstance(t, dict) and "name" in t:
                tools_by_name[t["name"]] = t
        missing = [name for name in required_tools if name not in tools_by_name]
        if missing:
            raise AssertionError(f"missing required MCP tools in tools/list: {missing}")
        record("copilot_mcp_tools_list", True)

        t_mood = tools_by_name["scene.set_mood"]
        t_atmo = tools_by_name["render.set_atmosphere"]
        t_mat = tools_by_name["material.create_procedural"]
        t_mesh = tools_by_name["procedural.create_mesh"]
        t_light = tools_by_name["light.spawn"]
        t_cam = tools_by_name["camera.set_view"]

        mood_k = pick_prop(t_mood, ["mood", "preset", "name"], "mood")
        fog_k = pick_prop(t_atmo, ["fog_density", "density", "fog"], "fog_density")
        elev_k = pick_prop(
            t_atmo, ["sun_elevation", "sun_elevation_deg", "elevation"], "sun_elevation"
        )
        mat_name_k = pick_prop(t_mat, ["name", "id", "material_name"], "name")
        mat_preset_k = pick_prop(t_mat, ["preset", "kind", "type", "pattern"], "preset")
        mat_color_k = pick_prop(t_mat, ["color", "base_color"], "color")
        mat_rough_k = pick_prop(t_mat, ["roughness"], "roughness")
        mat_metal_k = pick_prop(t_mat, ["metallic"], "metallic")

        mesh_name_k = pick_prop(t_mesh, ["name", "entity_name"], "name")
        mesh_shape_k = pick_prop(
            t_mesh, ["shape", "primitive", "kind", "preset", "type"], "shape"
        )
        mesh_pos_k = pick_prop(t_mesh, ["position", "pos"], "position")
        mesh_scale_k = pick_prop(t_mesh, ["scale"], "scale")
        mesh_mat_k = pick_prop(t_mesh, ["material", "material_name"], "material")

        light_kind_k = pick_prop(t_light, ["kind", "type", "light_type"], "kind")
        light_pos_k = pick_prop(t_light, ["position", "pos"], "position")
        light_col_k = pick_prop(t_light, ["color"], "color")
        light_int_k = pick_prop(t_light, ["intensity"], "intensity")
        light_rad_k = pick_prop(t_light, ["radius"], "radius")

        cam_eye_k = pick_prop(t_cam, ["eye", "position", "pos"], "eye")
        cam_tgt_k = pick_prop(t_cam, ["target", "look_at", "center"], "target")
        cam_fov_k = pick_prop(t_cam, ["fov_deg", "fov"], "fov_deg")

        # Case 4: scene.batch_apply -> render.capture_viewport -> ecs.query_entities
        batch_ok = False
        count_initial = 0
        shot_initial = os.path.join(proj_dir, "captures/shot_initial.png")
        try:
            t_batch = tools_by_name["scene.batch_apply"]
            ops_key = pick_prop(
                t_batch,
                ["operations", "ops", "steps", "actions", "commands"],
                "operations",
            )
            batch_ops = [
                {"tool": "scene.set_mood", "arguments": {mood_k: "golden_hour"}},
                {
                    "tool": "render.set_atmosphere",
                    "arguments": {fog_k: 0.015, elev_k: 28.0},
                },
                {
                    "tool": "material.create_procedural",
                    "arguments": {
                        mat_name_k: "copilot_bronze",
                        mat_preset_k: "pbr",
                        mat_color_k: [0.85, 0.62, 0.30],
                        mat_rough_k: 0.28,
                        mat_metal_k: 0.88,
                    },
                },
                {
                    "tool": "procedural.create_mesh",
                    "arguments": {
                        mesh_name_k: "copilot_plinth",
                        mesh_shape_k: "box",
                        mesh_pos_k: [0.0, 0.0, 0.0],
                        mesh_scale_k: [3.2, 0.4, 3.2],
                        mesh_mat_k: "copilot_bronze",
                    },
                },
                {
                    "tool": "procedural.create_mesh",
                    "arguments": {
                        mesh_name_k: "copilot_orb",
                        mesh_shape_k: "sphere",
                        mesh_pos_k: [0.0, 1.15, 0.0],
                        mesh_scale_k: [0.8, 0.8, 0.8],
                        mesh_mat_k: "copilot_bronze",
                    },
                },
                {
                    "tool": "light.spawn",
                    "arguments": {
                        light_kind_k: "point",
                        light_pos_k: [1.5, 3.0, 2.2],
                        light_col_k: [1.0, 0.82, 0.52],
                        light_int_k: 16.0,
                        light_rad_k: 12.0,
                    },
                },
                {
                    "tool": "camera.set_view",
                    "arguments": {
                        cam_eye_k: [0.0, 2.8, 6.2],
                        cam_tgt_k: [0.0, 0.8, 0.0],
                        cam_fov_k: 52.0,
                    },
                },
            ]
            _ = client.call_tool("scene.batch_apply", {ops_key: batch_ops})
            cap_init = client.call_tool(
                "render.capture_viewport",
                {"output_path": "captures/shot_initial.png", "width": 320, "height": 180},
            )
            if not os.path.isfile(shot_initial):
                raise AssertionError(f"missing captures/shot_initial.png: {cap_init!r}")
            run_png_nonblank(shot_initial)

            q_init = client.call_tool("ecs.query_entities", {})
            count_initial = len(q_init.get("entities", []))
            if count_initial < 2:
                raise AssertionError(
                    f"expected >= 2 entities after scene.batch_apply, got {count_initial}: {q_init!r}"
                )
            batch_ok = True
            record("copilot_batch_apply_and_capture", True)
        except Exception as exc:
            record("copilot_batch_apply_and_capture", False, str(exc))

        # Case 5: Undo / Redo via studio.undo_redo
        if not batch_ok:
            record(
                "copilot_undo_redo_roundtrip",
                False,
                "skipped because copilot_batch_apply_and_capture failed",
            )
        else:
            try:
                _ = client.call_tool("studio.undo_redo", {"action": "undo", "steps": 1})
                q_undone = client.call_tool("ecs.query_entities", {})
                count_undone = len(q_undone.get("entities", []))
                if count_undone >= count_initial:
                    raise AssertionError(
                        f"undo did not revert entity count: undone={count_undone} vs initial={count_initial}"
                    )
                shot_undone = os.path.join(proj_dir, "captures/shot_undone.png")
                _ = client.call_tool(
                    "render.capture_viewport",
                    {"output_path": "captures/shot_undone.png", "width": 320, "height": 180},
                )
                run_png_diff(shot_initial, shot_undone, 0.01)

                _ = client.call_tool("studio.undo_redo", {"action": "redo", "steps": 1})
                q_redone = client.call_tool("ecs.query_entities", {})
                count_redone = len(q_redone.get("entities", []))
                if count_redone != count_initial:
                    raise AssertionError(
                        f"redo did not restore entity count: redone={count_redone} vs initial={count_initial}"
                    )
                shot_redone = os.path.join(proj_dir, "captures/shot_redone.png")
                _ = client.call_tool(
                    "render.capture_viewport",
                    {"output_path": "captures/shot_redone.png", "width": 320, "height": 180},
                )
                run_png_nonblank(shot_redone)
                assert_png_matches(shot_initial, shot_redone, max_diff_frac=0.02)
                record("copilot_undo_redo_roundtrip", True)
            except Exception as exc:
                record("copilot_undo_redo_roundtrip", False, str(exc))

        # Case 6: scene.save -> mutate -> scene.load -> render.capture_viewport consistency
        if not batch_ok:
            record(
                "copilot_scene_save_load_roundtrip",
                False,
                "skipped because copilot_batch_apply_and_capture failed",
            )
        else:
            try:
                t_save = tools_by_name["scene.save"]
                save_k = pick_prop(t_save, ["path", "scene_path", "file_path"], "path")
                _ = client.call_tool("scene.save", {save_k: "scenes/copilot_roundtrip.flscn"})
                if not os.path.isfile(os.path.join(proj_dir, "scenes/copilot_roundtrip.flscn")):
                    raise AssertionError("scene.save did not write scenes/copilot_roundtrip.flscn")

                # Mutate scene before reloading
                _ = client.call_tool("scene.set_mood", {mood_k: "moonlit_fog"})
                q_cur = client.call_tool("ecs.query_entities", {})
                cur_ents = q_cur.get("entities", [])
                if cur_ents:
                    first_id = cur_ents[0].get("entity_id")
                    if isinstance(first_id, int) and not isinstance(first_id, bool):
                        _ = client.call_tool("ecs.despawn_entity", {"entity_id": first_id})

                t_load = tools_by_name["scene.load"]
                load_k = pick_prop(t_load, ["path", "scene_path", "file_path"], "path")
                _ = client.call_tool("scene.load", {load_k: "scenes/copilot_roundtrip.flscn"})
                q_reloaded = client.call_tool("ecs.query_entities", {})
                count_reloaded = len(q_reloaded.get("entities", []))
                if count_reloaded != count_initial:
                    raise AssertionError(
                        f"scene.load entity count mismatch: reloaded={count_reloaded} vs initial={count_initial}"
                    )

                shot_reloaded = os.path.join(proj_dir, "captures/shot_reloaded.png")
                _ = client.call_tool(
                    "render.capture_viewport",
                    {"output_path": "captures/shot_reloaded.png", "width": 320, "height": 180},
                )
                run_png_nonblank(shot_reloaded)
                assert_png_matches(shot_initial, shot_reloaded, max_diff_frac=0.02)
                record("copilot_scene_save_load_roundtrip", True)
            except Exception as exc:
                record("copilot_scene_save_load_roundtrip", False, str(exc))

        body_done = True
        client.close()
        session_clean_closed = True

except Exception as exc:
    if "copilot_mcp_tools_list" not in results_map:
        record("copilot_mcp_tools_list", False, str(exc))
    for cname in MCP_CASE_ORDER[1:]:
        if cname not in results_map:
            record(cname, False, f"prerequisite MCP tools/list failed: {exc}")
    if body_done and not session_clean_closed:
        marked = False
        for cname in reversed(MCP_CASE_ORDER):
            ok_prev, _ = results_map.get(cname, (False, ""))
            if ok_prev:
                record(cname, False, f"MCP server shutdown error: {exc}")
                marked = True
                break
        if not marked:
            first_c = MCP_CASE_ORDER[0]
            _, prev_reason = results_map.get(first_c, (False, ""))
            suffix = f"MCP server shutdown error: {exc}"
            record(first_c, False, f"{prev_reason}; {suffix}" if prev_reason else suffix)

results = [
    {"name": cname, "ok": results_map[cname][0], "reason": results_map[cname][1]}
    for cname in MCP_CASE_ORDER
    if cname in results_map
]
with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
PY
PY_RC=$?
set -e

if [[ -f "$RESULTS_JSON" ]]; then
    while IFS=$'\t' read -r cname cok creason; do
        if [[ "$cok" == "True" ]]; then
            record_case_pass "$cname"
        else
            record_case_fail "$cname" "$creason"
        fi
    done < <(PYTHONDONTWRITEBYTECODE=1 python3 -B - "$RESULTS_JSON" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    for row in json.load(f):
        reason = str(row.get("reason", "")).replace("\t", " ").replace("\n", " ")
        print(f"{row['name']}\t{bool(row['ok'])}\t{reason}")
PY
)
else
    for cname in \
        "copilot_mcp_tools_list" \
        "copilot_batch_apply_and_capture" \
        "copilot_undo_redo_roundtrip" \
        "copilot_scene_save_load_roundtrip"; do
        record_case_fail "$cname" "python MCP harness failed (rc=${PY_RC}) before writing results"
    done
fi

print_creative_summary
