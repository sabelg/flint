#!/usr/bin/env bash
# PHASES: m4
# Tier 1 Feature Coverage: Area A5 — Art MCP v2 Tools, scene.batch_apply & render.capture_viewport (F19, F20)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t1_m4_art_mcp"

if ! resolve_bin "flint-studio" "studio"; then
    record_case_fail "m4_art_mcp_tools_registered_and_schemas" "resolve_bin flint-studio failed"
    print_creative_summary
fi

PROJ_DIR="${TMPD}/art_mcp_proj"
mkdir -p "${PROJ_DIR}/scenes" "${PROJ_DIR}/build"

cat >"${PROJ_DIR}/flint.toml" <<'TOML'
[project]
name = "art_mcp_test_proj"
entry_scene = "scenes/main.flscn"
TOML

python3 -B - "${PROJ_DIR}/scenes/main.flscn" <<'PY'
import json, sys
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump({"format": "flscn", "version": 2, "name": "ArtMcpMain", "entities": []}, f)
PY

RESULTS_TSV="${TMPD}/art_mcp_results.tsv"
PNG_INSPECT="${CREATIVE_COMMON_DIR}/png_inspect.py"

PYTHONPATH="${MCP_CLIENT_DIR}${PYTHONPATH:+:$PYTHONPATH}" timeout -k 5 300 python3 -B - \
    "$RESOLVED_BIN" "$PROJ_DIR" "$PNG_INSPECT" "$RESULTS_TSV" <<'PY' || true
import os
import subprocess
import sys
from mcp_client import McpStdioClient

studio_bin, proj_dir, png_inspect, out_tsv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

CASE_ORDER = [
    "m4_art_mcp_tools_registered_and_schemas",
    "m4_art_mcp_scene_set_mood_and_capture",
    "m4_art_mcp_render_set_atmosphere",
    "m4_art_mcp_procedural_create_mesh",
    "m4_art_mcp_material_create_procedural",
    "m4_art_mcp_light_spawn_and_camera_set_view",
    "m4_art_mcp_batch_apply_single_tx_and_undo",
    "m4_art_mcp_ndjson_and_capture_flip",
]
results: dict[str, tuple[bool, str]] = {}


def record(name: str, ok: bool, reason: str = "") -> None:
    if name in results and not results[name][0]:
        return
    results[name] = (ok, reason)


def pick_arg(props: dict, candidates: list[str], default: str) -> str:
    for c in candidates:
        if c in props:
            return c
    return default


def check_nonblank(rel_path: str, min_w: int = 128, min_h: int = 72, min_colors: int = 8) -> tuple[bool, str]:
    full = os.path.join(proj_dir, rel_path)
    if not os.path.isfile(full):
        return False, f"missing capture {rel_path}"
    proc = subprocess.run(
        [sys.executable, "-B", png_inspect, "check-nonblank", full, str(min_w), str(min_h), str(min_colors), "--ignore-alpha"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip() or f"check-nonblank rc={proc.returncode}"
    return True, ""


def check_diff(rel_a: str, rel_b: str, min_frac: float = 0.01) -> tuple[bool, str]:
    fa = os.path.join(proj_dir, rel_a)
    fb = os.path.join(proj_dir, rel_b)
    proc = subprocess.run(
        [sys.executable, "-B", png_inspect, "check-diff", fa, fb, str(min_frac), "--ignore-alpha"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip() or f"check-diff rc={proc.returncode}"
    return True, ""


tool_map: dict[str, dict] = {}
required_art_tools = [
    "scene.set_mood",
    "render.set_atmosphere",
    "procedural.create_mesh",
    "material.create_procedural",
    "light.spawn",
    "camera.set_view",
    "scene.batch_apply",
    "render.capture_viewport",
]

base_cap = "build/cap_base.png"
mood_cap = "build/cap_mood.png"
atmo_cap = "build/cap_atmo.png"
mat_cap = "build/cap_mat.png"
cam_cap = "build/cap_cam.png"

try:
    with McpStdioClient([studio_bin, "--project", proj_dir, "--mcp-stdio"], cwd=proj_dir, framing="cl", timeout=30.0) as client:
        init_res = client.initialize()
        if init_res.get("protocolVersion") != "2025-06-18":
            raise AssertionError(f"Unexpected protocolVersion: {init_res!r}")
        client.notify_initialized()

        tools = client.list_tools()
        for t in tools:
            if isinstance(t, dict) and "name" in t:
                tool_map[t["name"]] = t.get("inputSchema", {})

        missing = [n for n in required_art_tools if n not in tool_map]
        if missing:
            record("m4_art_mcp_tools_registered_and_schemas", False, f"missing Art MCP tool(s) (pending M4): {', '.join(missing)}")
        else:
            bad_schemas = [
                n for n in required_art_tools
                if not isinstance(tool_map[n], dict) or not isinstance(tool_map[n].get("properties"), dict)
            ]
            if bad_schemas:
                record("m4_art_mcp_tools_registered_and_schemas", False, f"invalid inputSchema.properties for: {', '.join(bad_schemas)}")
            else:
                record("m4_art_mcp_tools_registered_and_schemas", True)

        # Spawn a reference box + baseline capture
        try:
            _ = client.call_tool(
                "ecs.spawn_entity",
                {"name": "ArtFloor", "position": [0.0, -0.5, 0.0], "scale": [8.0, 0.4, 8.0]},
            )
            _ = client.call_tool(
                "ecs.spawn_entity",
                {"name": "ArtHero", "position": [0.0, 0.5, 0.0], "scale": [1.4, 1.4, 1.4]},
            )
            cap0 = client.call_tool("render.capture_viewport", {"output_path": base_cap, "width": 320, "height": 180})
            if cap0.get("ok") is not True:
                raise AssertionError(f"baseline capture failed: {cap0!r}")
        except Exception as exc:
            for c in CASE_ORDER[1:7]:
                record(c, False, f"baseline scene/capture failed: {exc}")

        # Case 2: scene.set_mood
        if "scene.set_mood" not in tool_map:
            record("m4_art_mcp_scene_set_mood_and_capture", False, "scene.set_mood not registered (pending M4)")
        else:
            try:
                props = tool_map["scene.set_mood"].get("properties", {})
                k_mood = pick_arg(props, ["mood", "preset", "name"], "mood")
                res = client.call_tool("scene.set_mood", {k_mood: "neon_rain"})
                if res.get("ok") is not True:
                    raise AssertionError(f"scene.set_mood failed: {res!r}")
                _ = client.call_tool("render.capture_viewport", {"output_path": mood_cap, "width": 320, "height": 180})
                ok_nb, err_nb = check_nonblank(mood_cap, 320, 180, 8)
                ok_df, err_df = check_diff(base_cap, mood_cap, 0.02)
                if not ok_nb:
                    record("m4_art_mcp_scene_set_mood_and_capture", False, err_nb)
                elif not ok_df:
                    record("m4_art_mcp_scene_set_mood_and_capture", False, f"mood did not change viewport: {err_df}")
                else:
                    record("m4_art_mcp_scene_set_mood_and_capture", True)
            except Exception as exc:
                record("m4_art_mcp_scene_set_mood_and_capture", False, str(exc))

        # Case 3: render.set_atmosphere
        if "render.set_atmosphere" not in tool_map:
            record("m4_art_mcp_render_set_atmosphere", False, "render.set_atmosphere not registered (pending M4)")
        else:
            try:
                props = tool_map["render.set_atmosphere"].get("properties", {})
                args = {}
                if "sun_azimuth" in props:
                    args["sun_azimuth"] = 120.0
                elif "azimuth" in props:
                    args["azimuth"] = 120.0
                if "sun_elevation" in props:
                    args["sun_elevation"] = 18.0
                elif "elevation" in props:
                    args["elevation"] = 18.0
                if "fog_density" in props:
                    args["fog_density"] = 0.025
                if "exposure" in props:
                    args["exposure"] = 1.45
                if "cloud_coverage" in props:
                    args["cloud_coverage"] = 0.65
                if not args and props:
                    first_k = next(iter(props.keys()))
                    args[first_k] = 0.5
                res = client.call_tool("render.set_atmosphere", args)
                if res.get("ok") is not True:
                    raise AssertionError(f"render.set_atmosphere failed: {res!r}")
                _ = client.call_tool("render.capture_viewport", {"output_path": atmo_cap, "width": 320, "height": 180})
                ok_nb, err_nb = check_nonblank(atmo_cap, 320, 180, 8)
                prev = mood_cap if os.path.isfile(os.path.join(proj_dir, mood_cap)) else base_cap
                ok_df, err_df = check_diff(prev, atmo_cap, 0.01)
                if not ok_nb:
                    record("m4_art_mcp_render_set_atmosphere", False, err_nb)
                elif not ok_df:
                    record("m4_art_mcp_render_set_atmosphere", False, f"atmosphere did not change viewport: {err_df}")
                else:
                    record("m4_art_mcp_render_set_atmosphere", True)
            except Exception as exc:
                record("m4_art_mcp_render_set_atmosphere", False, str(exc))

        # Case 4: procedural.create_mesh
        created_eid = None
        if "procedural.create_mesh" not in tool_map:
            record("m4_art_mcp_procedural_create_mesh", False, "procedural.create_mesh not registered (pending M4)")
        else:
            try:
                before_q = client.call_tool("ecs.query_entities", {})
                before_n = len(before_q.get("entities", []))
                props = tool_map["procedural.create_mesh"].get("properties", {})
                k_shape = pick_arg(props, ["shape", "kind", "primitive", "type"], "shape")
                args = {k_shape: "torus"}
                if "name" in props:
                    args["name"] = "ArtTorus"
                if "position" in props:
                    args["position"] = [1.5, 1.0, 0.0]
                res = client.call_tool("procedural.create_mesh", args)
                if res.get("ok") is not True:
                    raise AssertionError(f"procedural.create_mesh failed: {res!r}")
                created_eid = res.get("entity_id")
                after_q = client.call_tool("ecs.query_entities", {})
                after_n = len(after_q.get("entities", []))
                if after_n <= before_n:
                    raise AssertionError(f"entity count did not increase ({before_n} -> {after_n})")
                record("m4_art_mcp_procedural_create_mesh", True)
            except Exception as exc:
                record("m4_art_mcp_procedural_create_mesh", False, str(exc))

        # Case 5: material.create_procedural
        if "material.create_procedural" not in tool_map:
            record("m4_art_mcp_material_create_procedural", False, "material.create_procedural not registered (pending M4)")
        else:
            try:
                props = tool_map["material.create_procedural"].get("properties", {})
                k_pat = pick_arg(props, ["pattern", "preset", "type", "kind"], "pattern")
                args: dict = {k_pat: "wood_grain"}
                if "name" in props:
                    args["name"] = "ArtWood"
                if "color" in props:
                    args["color"] = [0.85, 0.45, 0.18]
                if "roughness" in props:
                    args["roughness"] = 0.42
                if "entity_id" in props and isinstance(created_eid, int):
                    args["entity_id"] = created_eid
                res = client.call_tool("material.create_procedural", args)
                if res.get("ok") is not True:
                    raise AssertionError(f"material.create_procedural failed: {res!r}")
                _ = client.call_tool("render.capture_viewport", {"output_path": mat_cap, "width": 320, "height": 180})
                ok_nb, err_nb = check_nonblank(mat_cap, 320, 180, 8)
                prev = (
                    atmo_cap
                    if os.path.isfile(os.path.join(proj_dir, atmo_cap))
                    else (mood_cap if os.path.isfile(os.path.join(proj_dir, mood_cap)) else base_cap)
                )
                ok_df, err_df = check_diff(prev, mat_cap, 0.005)
                if not ok_nb:
                    record("m4_art_mcp_material_create_procedural", False, err_nb)
                elif not ok_df:
                    record("m4_art_mcp_material_create_procedural", False, f"material/mesh did not change viewport: {err_df}")
                else:
                    record("m4_art_mcp_material_create_procedural", True)
            except Exception as exc:
                record("m4_art_mcp_material_create_procedural", False, str(exc))

        # Case 6: light.spawn + camera.set_view
        if "light.spawn" not in tool_map or "camera.set_view" not in tool_map:
            record("m4_art_mcp_light_spawn_and_camera_set_view", False, "light.spawn or camera.set_view not registered (pending M4)")
        else:
            try:
                l_props = tool_map["light.spawn"].get("properties", {})
                l_args: dict = {}
                if "kind" in l_props:
                    l_args["kind"] = "point"
                elif "type" in l_props:
                    l_args["type"] = "point"
                if "position" in l_props:
                    l_args["position"] = [-1.5, 2.5, 2.0]
                if "color" in l_props:
                    l_args["color"] = [1.0, 0.4, 0.15]
                if "intensity" in l_props:
                    l_args["intensity"] = 24.0
                l_res = client.call_tool("light.spawn", l_args)
                if l_res.get("ok") is not True:
                    raise AssertionError(f"light.spawn failed: {l_res!r}")

                c_props = tool_map["camera.set_view"].get("properties", {})
                k_eye = pick_arg(c_props, ["eye", "position"], "eye")
                k_tgt = pick_arg(c_props, ["target", "look_at"], "target")
                c_args: dict = {k_eye: [4.5, 3.0, 5.5], k_tgt: [0.0, 0.5, 0.0]}
                if "fov_deg" in c_props:
                    c_args["fov_deg"] = 50.0
                elif "fov" in c_props:
                    c_args["fov"] = 50.0
                c_res = client.call_tool("camera.set_view", c_args)
                if c_res.get("ok") is not True:
                    raise AssertionError(f"camera.set_view failed: {c_res!r}")

                _ = client.call_tool("render.capture_viewport", {"output_path": cam_cap, "width": 320, "height": 180})
                ok_nb, err_nb = check_nonblank(cam_cap, 320, 180, 8)
                prev = mat_cap if os.path.isfile(os.path.join(proj_dir, mat_cap)) else base_cap
                ok_df, err_df = check_diff(prev, cam_cap, 0.02)
                if not ok_nb:
                    record("m4_art_mcp_light_spawn_and_camera_set_view", False, err_nb)
                elif not ok_df:
                    record("m4_art_mcp_light_spawn_and_camera_set_view", False, f"light/camera did not change capture: {err_df}")
                else:
                    record("m4_art_mcp_light_spawn_and_camera_set_view", True)
            except Exception as exc:
                record("m4_art_mcp_light_spawn_and_camera_set_view", False, str(exc))

        # Case 7: scene.batch_apply single transaction + single undo/redo + atomic rollback
        if "scene.batch_apply" not in tool_map:
            record("m4_art_mcp_batch_apply_single_tx_and_undo", False, "scene.batch_apply not registered (pending M4)")
        else:
            try:
                pre_q = client.call_tool("ecs.query_entities", {})
                pre_hash = pre_q.get("state_hash")
                pre_count = len(pre_q.get("entities", []))

                b_props = tool_map["scene.batch_apply"].get("properties", {})
                k_ops = pick_arg(b_props, ["ops", "operations", "actions", "commands"], "ops")
                batch_ops = [
                    {"tool": "scene.set_mood", "arguments": {"mood": "stylized_meadow"}},
                    {"tool": "procedural.create_mesh", "arguments": {"shape": "sphere", "name": "BatchSphereA", "position": [-2.0, 1.0, 0.0]}},
                    {"tool": "procedural.create_mesh", "arguments": {"shape": "box", "name": "BatchBoxB", "position": [2.0, 1.0, 0.0]}},
                    {"tool": "light.spawn", "arguments": {"kind": "point", "position": [0.0, 4.0, 0.0], "color": [0.9, 0.95, 1.0], "intensity": 16.0}},
                ]
                b_res = client.call_tool("scene.batch_apply", {k_ops: batch_ops})
                if b_res.get("ok") is not True:
                    raise AssertionError(f"scene.batch_apply failed: {b_res!r}")

                post_q = client.call_tool("ecs.query_entities", {})
                post_count = len(post_q.get("entities", []))
                if post_count < pre_count + 2:
                    raise AssertionError(f"batch_apply expected >=2 new entities ({pre_count} -> {post_count})")

                undo_res = client.call_tool("studio.undo_redo", {"action": "undo", "steps": 1})
                if undo_res.get("ok") is not True:
                    raise AssertionError(f"single-step undo failed: {undo_res!r}")
                after_undo_q = client.call_tool("ecs.query_entities", {})
                after_undo_count = len(after_undo_q.get("entities", []))
                if after_undo_count != pre_count:
                    raise AssertionError(f"1 undo step did not revert whole batch ({after_undo_count} != {pre_count})")
                if pre_hash is not None and after_undo_q.get("state_hash") != pre_hash:
                    raise AssertionError("state_hash mismatch after 1-step batch undo")

                redo_res = client.call_tool("studio.undo_redo", {"action": "redo", "steps": 1})
                if redo_res.get("ok") is not True:
                    raise AssertionError(f"single-step redo failed: {redo_res!r}")
                after_redo_q = client.call_tool("ecs.query_entities", {})
                if len(after_redo_q.get("entities", [])) != post_count:
                    raise AssertionError("1 redo step did not restore whole batch")

                # Atomic rollback on invalid op inside batch
                bad_ops = [
                    {"tool": "procedural.create_mesh", "arguments": {"shape": "cone", "name": "ShouldRollback"}},
                    {"tool": "nonexistent.art_tool_xyz", "arguments": {}},
                ]
                _ = client.call_tool_expect_error("scene.batch_apply", {k_ops: bad_ops})
                after_bad_q = client.call_tool("ecs.query_entities", {})
                if len(after_bad_q.get("entities", [])) != post_count:
                    raise AssertionError("failed batch_apply leaked partial entity mutation")

                record("m4_art_mcp_batch_apply_single_tx_and_undo", True)
            except Exception as exc:
                record("m4_art_mcp_batch_apply_single_tx_and_undo", False, str(exc))

except Exception as exc:
    cl_session_err = f"CL MCP session error: {exc}"
    for c in CASE_ORDER[:-1]:
        if c not in results:
            record(c, False, cl_session_err)

# Case 8: NDJSON parity + FLIP diff via render.capture_viewport
try:
    with McpStdioClient([studio_bin, "--project", proj_dir, "--mcp-stdio"], cwd=proj_dir, framing="ndjson", timeout=30.0) as nd_client:
        nd_init = nd_client.initialize()
        if nd_init.get("protocolVersion") != "2025-06-18":
            raise AssertionError(f"NDJSON protocolVersion mismatch: {nd_init!r}")
        nd_client.notify_initialized()
        nd_tools = {t["name"]: t.get("inputSchema", {}) for t in nd_client.list_tools() if isinstance(t, dict) and "name" in t}
        if "scene.set_mood" not in nd_tools:
            raise AssertionError("Art MCP tools not registered in NDJSON session (pending M4)")
        _ = nd_client.call_tool("scene.set_mood", {"mood": "golden_hour"})
        cap_a = "build/nd_ref.png"
        cap_b = "build/nd_cur.png"
        _ = nd_client.call_tool("render.capture_viewport", {"output_path": cap_a, "width": 320, "height": 180})
        _ = nd_client.call_tool("scene.set_mood", {"mood": "moonlit_fog"})
        flip_sc = nd_client.call_tool(
            "render.capture_viewport",
            {"output_path": cap_b, "reference_path": cap_a, "width": 320, "height": 180},
        )
        if flip_sc.get("has_flip_diff") is not True:
            raise AssertionError(f"expected has_flip_diff=True, got {flip_sc!r}")
        flip_mean = flip_sc.get("flip_mean")
        if not isinstance(flip_mean, (int, float)) or flip_mean <= 0.0:
            raise AssertionError(f"expected positive flip_mean after mood change, got {flip_sc!r}")
    record("m4_art_mcp_ndjson_and_capture_flip", True)
except Exception as exc:
    record("m4_art_mcp_ndjson_and_capture_flip", False, str(exc))

with open(out_tsv, "w", encoding="utf-8") as f:
    for cname in CASE_ORDER:
        ok, reason = results.get(cname, (False, "case not executed"))
        clean_reason = reason.replace("\t", " ").replace("\n", " ")
        f.write(f"{cname}\t{'1' if ok else '0'}\t{clean_reason}\n")
PY

if [[ ! -f "$RESULTS_TSV" ]]; then
    record_case_fail "m4_art_mcp_tools_registered_and_schemas" "Python MCP harness failed to produce results TSV"
    print_creative_summary
fi

while IFS=$'\t' read -r cname cok creason; do
    if [[ "$cok" == "1" ]]; then
        record_case_pass "$cname"
    else
        record_case_fail "$cname" "$creason"
    fi
done <"$RESULTS_TSV"

print_creative_summary
