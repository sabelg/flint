#!/usr/bin/env bash
# AREA: r1 m0 m1 m3
# Tier 4 Real-World Application Scenarios (Scenarios 1, 2, 4, 6):
#   S1: Author 3D lit level (EnvironmentComponent, SpotLightComponent, TriggerVolume, baked NavMesh)
#       in project-rooted Studio -> save -> restart -> reload unchanged + PIE/Edit Esc/Del & UiContext safety
#   S2: Content pipeline: GLB + .flmat + .flrig + .flprefab -> skinned character idle -> save -> restart -> reload + MaterialOverrideComponent
#   S4: Headless MCP-driven full game creation, scene.save -> project.package -> validate_flpk_v3 & validate_png_dims
#   S6: Scene v1->v2 migration + unknown component opaque blob preservation + crash handler recovery

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/e2e_helpers.sh
source "${SCRIPT_DIR}/../common/e2e_helpers.sh"

make_isolated_tmp "flint_t4_studio_content"
resolve_mojo_env || {
    fail_test "t4_studio_content_toolchain" "resolve_mojo_env failed"
    print_summary_and_exit
}
resolve_studio_probes "$@" || exit 1


# ---------------------------------------------------------------------------
# Scenario 1: Author 3D lit level (EnvironmentComponent, SpotLightComponent,
#   TriggerVolume, baked NavMesh) in project-rooted Studio -> save -> restart
#   -> reload unchanged + verify PIE/Edit isolation (Esc/Del & UiContext)
# ---------------------------------------------------------------------------
test_t4_s1_author_lit_level_navmesh_save_restart_pie_isolation() {
    if ! resolve_bin "flint-studio" "studio"; then
        fail_test "t4_s1_author_lit_level_navmesh_save_restart_pie_isolation" "could not resolve flint-studio"
        return
    fi
    local studio_bin="$RESOLVED_BIN"

    local proj="${TMPD}/s1_proj"
    mkdir -p "${proj}/scenes" "${proj}/assets"

    # A. Mojo E2E Probe: EnvironmentComponent + SpotLightComponent + TriggerVolume + NavPlugin/NavMesh + UiContext + Esc/Del in PIE
    local s1_bin="${STUDIO_PROBE_DIR}/s1_probe"

    local probe_out probe_rc=0
    probe_out="$("$s1_bin" "${proj}/scenes/s1_level.flscn" 2>&1)" || probe_rc=$?
    if [[ "$probe_rc" -ne 0 ]]; then
        fail_test "t4_s1_author_lit_level_navmesh_save_restart_pie_isolation" "s1_probe runtime failed (rc=$probe_rc): $probe_out"
        return
    fi

    # B. Project-rooted Studio MCP persistence check (--project + scene.save -> restart -> scene.load)
    local py_out py_rc=0
    py_out="$(
        FLINT_STATE_DIR="${TMPD}/s1_mcp_state" XDG_STATE_HOME="${TMPD}/s1_mcp_xdg" \
        python3 -B - "$studio_bin" "$proj" "${SCRIPT_DIR}/../common" <<'PY' 2>&1
import sys
sys.path.insert(0, sys.argv[3])
from mcp_client import McpStdioClient

studio_bin, proj = sys.argv[1], sys.argv[2]
with McpStdioClient([studio_bin, "--project", proj, "--mcp-stdio"], cwd=proj, framing="cl", timeout=30.0, allow_stderr=True) as c1:
    c1.initialize()
    c1.notify_initialized()
    tools = {t["name"] for t in c1.list_tools()}
    missing = sorted({"scene.save", "scene.load"} - tools)
    if missing:
        raise SystemExit(f"M0/M3 contract pending; missing MCP tools: {missing}")
    c1.call_tool("scene.load", {"path": "scenes/s1_level.flscn"})
    q1 = c1.call_tool("ecs.query_entities", {})
    c1.call_tool("scene.save", {"path": "scenes/s1_roundtrip.flscn"})
    h1 = q1["state_hash"]

with McpStdioClient([studio_bin, "--project", proj, "--mcp-stdio"], cwd=proj, framing="cl", timeout=30.0, allow_stderr=True) as c2:
    c2.initialize()
    c2.notify_initialized()
    c2.call_tool("scene.load", {"path": "scenes/s1_roundtrip.flscn"})
    q2 = c2.call_tool("ecs.query_entities", {})
    if q2["state_hash"] != h1:
        raise SystemExit(f"Studio restart state_hash mismatch: {q2['state_hash']} != {h1}")
PY
    )" || py_rc=$?
    if [[ "$py_rc" -ne 0 ]]; then
        fail_test "t4_s1_author_lit_level_navmesh_save_restart_pie_isolation" "$py_out"
        return
    fi

    pass_test "t4_s1_author_lit_level_navmesh_save_restart_pie_isolation"
}

# ---------------------------------------------------------------------------
# Scenario 2: Content Pipeline — GLB + .flmat + .flrig + .flprefab -> skinned
#   character idle -> save -> restart Studio -> reload identically + MaterialOverrideComponent
# ---------------------------------------------------------------------------
test_t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload() {
    if ! resolve_bin "flint-studio" "studio"; then
        fail_test "t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload" "could not resolve flint-studio"
        return
    fi
    local studio_bin="$RESOLVED_BIN"

    local proj="${TMPD}/s2_proj"
    mkdir -p "${proj}/assets/chars" "${proj}/assets/materials" "${proj}/assets/prefabs" "${proj}/scenes"

    # Generate rigged glTF 2.0 hero.glb (3 joints + skin + Idle animation) via Python stdlib
    python3 -B - "${proj}/assets/chars/hero.glb" <<'PY'
import json, struct, sys

out_path = sys.argv[1]
positions = struct.pack("<9f", 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0)
normals = struct.pack("<9f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
joints0 = struct.pack("<12B", 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0)
weights0 = struct.pack("<12f", 0.5, 0.3, 0.2, 0.0, 0.5, 0.3, 0.2, 0.0, 0.5, 0.3, 0.2, 0.0)
indices = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"
inv_bind_1 = struct.pack("<16f", 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1)
inv_binds = inv_bind_1 * 3
anim_times = struct.pack("<2f", 0.0, 1.0)
anim_vals = struct.pack("<6f", 0.5, 0.4, 0.0, 0.5, 0.45, 0.0)

chunks = [positions, normals, joints0, weights0, indices, inv_binds, anim_times, anim_vals]
offsets = []
bin_blob = bytearray()
for c in chunks:
    while len(bin_blob) % 4 != 0:
        bin_blob.append(0)
    offsets.append((len(bin_blob), len(c)))
    bin_blob.extend(c)

gltf = {
    "asset": {"version": "2.0"},
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [
        {"name": "Root", "mesh": 0, "skin": 0, "children": [1]},
        {"name": "Spine", "translation": [0.0, 1.0, 0.0], "children": [2]},
        {"name": "Hand.R", "translation": [0.5, 0.4, 0.0]},
    ],
    "skins": [{"inverseBindMatrices": 5, "joints": [0, 1, 2]}],
    "meshes": [{
        "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3},
            "indices": 4,
        }]
    }],
    "animations": [{
        "name": "Idle",
        "channels": [{"sampler": 0, "target": {"node": 2, "path": "translation"}}],
        "samplers": [{"input": 6, "interpolation": "LINEAR", "output": 7}],
    }],
    "buffers": [{"byteLength": len(bin_blob)}],
    "bufferViews": [
        {"buffer": 0, "byteOffset": offsets[0][0], "byteLength": offsets[0][1]},
        {"buffer": 0, "byteOffset": offsets[1][0], "byteLength": offsets[1][1]},
        {"buffer": 0, "byteOffset": offsets[2][0], "byteLength": offsets[2][1]},
        {"buffer": 0, "byteOffset": offsets[3][0], "byteLength": offsets[3][1]},
        {"buffer": 0, "byteOffset": offsets[4][0], "byteLength": offsets[4][1]},
        {"buffer": 0, "byteOffset": offsets[5][0], "byteLength": offsets[5][1]},
        {"buffer": 0, "byteOffset": offsets[6][0], "byteLength": offsets[6][1]},
        {"buffer": 0, "byteOffset": offsets[7][0], "byteLength": offsets[7][1]},
    ],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [0.5, 1.0, 0.0]},
        {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
        {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
        {"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"},
        {"bufferView": 5, "componentType": 5126, "count": 3, "type": "MAT4"},
        {"bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
        {"bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC3"},
    ],
}
jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
while len(jbytes) % 4 != 0:
    jbytes += b" "
total_len = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
glb = (
    struct.pack("<III", 0x46546C67, 2, total_len)
    + struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes
    + struct.pack("<II", len(bin_blob), 0x004E4942) + bytes(bin_blob)
)
with open(out_path, "wb") as f:
    f.write(glb)
PY

    cat > "${proj}/assets/materials/hero_armor.flmat" <<'JSON'
{"base_color":[0.2,0.45,0.85],"roughness":0.3,"metallic":0.7,"emissive":[0.05,0.1,0.2],"clearcoat":0.6,"opacity":1.0}
JSON
    cat > "${proj}/assets/prefabs/hero_npc.flprefab" <<'JSON'
{"name":"hero_npc","entities":[{"name":"HeroNpc","mesh":"assets/chars/hero.glb","material":"assets/materials/hero_armor.flmat","rig":"assets/chars/hero.flrig","clip":"idle"}]}
JSON

    # Mojo probe: generate genuine FRIG (.flrig) + .flanim, verify skinned idle playback + MaterialOverrideComponent isolation across save/restart/reload
    local s2_bin="${STUDIO_PROBE_DIR}/s2_content_probe"
    local s2_out s2_rc=0
    s2_out="$("$s2_bin" "$proj" "${proj}/scenes/s2_mojo_roundtrip.flscn" 2>&1)" || s2_rc=$?
    if [[ "$s2_rc" -ne 0 ]]; then
        fail_test "t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload" "s2_content_probe failed (rc=$s2_rc): $s2_out"
        return
    fi

    # Check M1 Studio/MCP content pipeline end-to-end
    local py_out py_rc=0
    py_out="$(
        FLINT_STATE_DIR="${TMPD}/s2_state" XDG_STATE_HOME="${TMPD}/s2_xdg" \
        python3 -B - "$studio_bin" "$proj" "${SCRIPT_DIR}/../common" <<'PY' 2>&1
import sys
sys.path.insert(0, sys.argv[3])
from mcp_client import McpStdioClient

studio_bin, proj = sys.argv[1], sys.argv[2]

with McpStdioClient([studio_bin, "--project", proj, "--mcp-stdio"], cwd=proj, framing="cl", timeout=30.0, allow_stderr=True) as c1:
    c1.initialize()
    c1.notify_initialized()
    tools = {t["name"] for t in c1.list_tools()}
    needed = {"asset.import", "asset.list", "prefab.spawn", "material.assign", "scene.save", "scene.load"}
    missing = sorted(needed - tools)
    if missing:
        raise SystemExit(f"M1/M3 contract pending; missing MCP tools: {missing}")

    imp = c1.call_tool("asset.import", {"path": "assets/chars/hero.glb"})
    listed = c1.call_tool("asset.list", {"dir": "assets"})
    sp = c1.call_tool("prefab.spawn", {"path": "assets/prefabs/hero_npc.flprefab", "position": [0.0, 0.0, 0.0]})
    eids = sp.get("entity_ids") or ([sp["entity_id"]] if "entity_id" in sp else [])
    if not eids:
        raise SystemExit(f"prefab.spawn returned no entity ids: {sp}")
    c1.call_tool("material.assign", {"entity_id": eids[0], "material_path": "assets/materials/hero_armor.flmat"})
    c1.call_tool("scene.save", {"path": "scenes/s2_content.flscn"})
    q1 = c1.call_tool("ecs.query_entities", {})
    names1 = [e.get("name", "") for e in q1.get("entities", [])]
    if q1.get("count", 0) < 1 or "HeroNpc" not in names1:
        raise SystemExit(f"Scenario 2 HeroNpc missing before save: {q1}")
    cap1 = c1.call_tool("render.capture_viewport", {"output_path": "scenes/s2_before.png", "width": 320, "height": 180})

with McpStdioClient([studio_bin, "--project", proj, "--mcp-stdio"], cwd=proj, framing="cl", timeout=30.0, allow_stderr=True) as c2:
    c2.initialize()
    c2.notify_initialized()
    c2.call_tool("scene.load", {"path": "scenes/s2_content.flscn"})
    q2 = c2.call_tool("ecs.query_entities", {})
    names2 = [e.get("name", "") for e in q2.get("entities", [])]
    if q2.get("count", 0) < 1 or "HeroNpc" not in names2:
        raise SystemExit(f"Scenario 2 HeroNpc missing after scene.load: {q2}")
    if q2["state_hash"] != q1["state_hash"] or q2["count"] != q1["count"]:
        raise SystemExit(f"Scenario 2 restart reload mismatch: {q2} vs {q1}")
    cap2 = c2.call_tool("render.capture_viewport", {
        "output_path": "scenes/s2_after.png",
        "reference_path": "scenes/s2_before.png",
        "width": 320,
        "height": 180,
    })
    if cap2.get("has_flip_diff") is not True:
        raise SystemExit(f"Scenario 2 FLIP diff was not computed (has_flip_diff={cap2.get('has_flip_diff')}): {cap2}")
    if cap2.get("flip_mean", 1.0) > 0.02:
        raise SystemExit(f"Scenario 2 reload render diverged: flip_mean={cap2.get('flip_mean')}")
PY
    )" || py_rc=$?
    if [[ "$py_rc" -ne 0 ]]; then
        fail_test "t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload" "$py_out"
        return
    fi

    if ! validate_png_dims "${proj}/scenes/s2_after.png" 320 180; then
        fail_test "t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload" "s2_after.png invalid"
        return
    fi

    pass_test "t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload"
}

# ---------------------------------------------------------------------------
# Scenario 4: Headless MCP-driven full game creation -> scene.save ->
#   project.package -> verify cooked .flpk (validate_flpk_v3) & PNG (validate_png_dims)
# ---------------------------------------------------------------------------
test_t4_s4_headless_mcp_full_game_create_save_package() {
    if ! resolve_bin "flint-studio" "studio"; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "could not resolve flint-studio"
        return
    fi
    local studio_bin="$RESOLVED_BIN"

    local proj="${TMPD}/s4_mcp_game"
    if ! bash "${ROOT}/tools/flint.sh" new "$proj" >/dev/null 2>&1; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "flint.sh new failed"
        return
    fi
    mkdir -p "${proj}/assets" "${proj}/scenes" "${proj}/build"

    local py_out py_rc=0
    py_out="$(
        FLINT_STATE_DIR="${TMPD}/s4_state" XDG_STATE_HOME="${TMPD}/s4_xdg" \
        python3 -B - "$studio_bin" "$proj" "${SCRIPT_DIR}/../common" <<'PY' 2>&1
import sys
sys.path.insert(0, sys.argv[3])
from mcp_client import McpStdioClient

studio_bin, proj = sys.argv[1], sys.argv[2]

with McpStdioClient([studio_bin, "--project", proj, "--mcp-stdio"], cwd=proj, framing="cl", timeout=30.0, allow_stderr=True) as c:
    c.initialize()
    c.notify_initialized()
    tools = {t["name"] for t in c.list_tools()}

    # Author level geometry & props via MCP
    c.call_tool("ecs.spawn_entity", {"name": "Floor", "position": [0.0, -0.5, 0.0], "scale": [12.0, 1.0, 12.0], "collider": "box", "mass": 0.0})
    orb = c.call_tool("procedural.generate_asset", {
        "preset": "material_orb",
        "output_glb_path": "assets/orb.glb",
        "spawn_in_scene": True,
        "position": [0.0, 1.5, 0.0],
    })
    c.call_tool("render.configure_npr_cel", {"entity_id": orb["spawned_entity_id"], "shading_mode": "npr_cel"})
    c.call_tool("render.capture_viewport", {"output_path": "build/s4_preview.png", "width": 320, "height": 180})

    missing = sorted({"scene.save", "project.package"} - tools)
    if missing:
        raise SystemExit(f"M0/M3 contract pending; missing MCP tools: {missing}")

    c.call_tool("scene.save", {"path": "assets/main.flscn"})
    c.call_tool("project.package", {"output_dir": "dist/s4_game"}, timeout=900.0)
PY
    )" || py_rc=$?
    if [[ "$py_rc" -ne 0 ]]; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "$py_out"
        return
    fi

    if ! validate_png_dims "${proj}/build/s4_preview.png" 320 180; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "s4_preview.png failed validate_png_dims"
        return
    fi

    local dist="${proj}/dist/s4_game"
    if [[ ! -x "${dist}/run.sh" || ! -f "${dist}/assets.flpk" ]]; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "packaged bundle missing run.sh or assets.flpk"
        return
    fi
    if ! validate_flpk_v3 "${dist}/assets.flpk" "orb.glb" "main.flscn"; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "assets.flpk missing orb.glb or main.flscn"
        return
    fi

    local reloc="${TMPD}/s4_isolated/game"
    mkdir -p "$(dirname "$reloc")"
    cp -a "$dist" "$reloc"

    local run_out run_rc=0
    run_out="$(FLINT_STATE_DIR="${TMPD}/s4_run_state" XDG_STATE_HOME="${TMPD}/s4_run_xdg" run_in_clean_env "$reloc" ./run.sh --shots --out "${reloc}/ship_shot.png" 2>&1)" || run_rc=$?
    if [[ "$run_rc" -ne 0 || ! -s "${reloc}/ship_shot.png" ]]; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "packaged run.sh --shots failed (rc=$run_rc): $run_out"
        return
    fi
    if ! validate_png_dims "${reloc}/ship_shot.png" 1280 720; then
        fail_test "t4_s4_headless_mcp_full_game_create_save_package" "ship_shot.png invalid"
        return
    fi

    pass_test "t4_s4_headless_mcp_full_game_create_save_package"
}

# ---------------------------------------------------------------------------
# Scenario 6: Scene v1->v2 migration + unknown component opaque blob preservation
#             + crash handler recovery (FLINT_CRASH / <state>/crashes/.../crash.txt)
# ---------------------------------------------------------------------------
test_t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler() {
    # Part A: Crash handler verification through scaffolded app_name project
    local proj="${TMPD}/s6_crash_app"
    if ! bash "${ROOT}/tools/flint.sh" new "$proj" >/dev/null 2>&1; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "flint.sh new failed"
        return
    fi
    if ! grep -q "enable_crash_handler=True" "${proj}/src/main.mojo" || ! grep -q "start_log(cfg.app_name)" "${proj}/src/main.mojo"; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "scaffold missing enable_crash_handler=True or start_log(cfg.app_name)"
        return
    fi

    local crash_probe_src="${TMPD}/s6_crash_probe.mojo"
    local crash_probe_bin="${TMPD}/bin/s6_crash_probe"
    cat >"$crash_probe_src" <<'MOJO'
from std.ffi import external_call
from flint.app import AppConfig, EngineApp
from flint.core.log import LOG_CORE, flush_log, log_info, start_log

def main() raises:
    _ = start_log("s6_crash_app")
    var app = EngineApp(AppConfig(title="s6_crash_app", headless=True, enable_crash_handler=True))
    app.startup()
    log_info(LOG_CORE, "s6_crash_trigger")
    _ = flush_log()
    external_call["abort", NoneType]()
MOJO
    if ! "$MOJO_BIN" build -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror "$crash_probe_src" -o "$crash_probe_bin" >/dev/null 2>&1; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "failed to compile s6_crash_probe.mojo"
        return
    fi

    local crash_state="${TMPD}/s6_crash_state"
    local crash_err="${TMPD}/s6_crash.stderr"
    local crash_rc=0
    bash -c 'FLINT_STATE_DIR="$1" XDG_STATE_HOME="$2" "$3" >/dev/null 2>"$4"' _ "$crash_state" "${TMPD}/s6_xdg" "$crash_probe_bin" "$crash_err" >/dev/null 2>&1 || crash_rc=$?
    if [[ "$crash_rc" -eq 0 ]]; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "crash probe exited 0"
        return
    fi
    if ! grep -q "FLINT_CRASH" "$crash_err" || grep -qi "SHARDDEPTH" "$crash_err"; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "stderr missing FLINT_CRASH or contains SHARDDEPTH: $(cat "$crash_err")"
        return
    fi
    local crash_txt
    crash_txt="$(find "${crash_state}/crashes" -name 'crash.txt' -print -quit 2>/dev/null || true)"
    if [[ -z "$crash_txt" || ! -s "$crash_txt" ]]; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "crash.txt not created under ${crash_state}/crashes"
        return
    fi
    if grep -qi "sharddepth" "$crash_txt" || ! grep -q "s6_crash_app" "$crash_txt"; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "crash.txt invalid (expected s6_crash_app, no sharddepth): $(head -n 8 "$crash_txt")"
        return
    fi

    # Part B: Scene v1 -> v2 migration + unknown component opaque blob preservation
    local v1_scene="${TMPD}/s6_v1_unknown.flscn"
    cat > "$v1_scene" <<'JSON'
{"format":"flscn","version":1,"name":"legacy_level","entities":[{"slot":0,"parent":-1,"components":{"LocalTransform":{"position":[3.0,4.0,5.0],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]},"UnknownCustomAi":{"aggro_range":12.5,"faction":"rogue"}}}]}
JSON

    local scene_probe_src="${TMPD}/s6_scene_probe.mojo"
    local scene_probe_bin="${TMPD}/bin/s6_scene_probe"
    cat >"$scene_probe_src" <<'MOJO'
from std.sys import argv
from flint.ecs.world import World
from flint.scene.scene import SCENE_SCHEMA_VERSION, ComponentRegistry, Scene

def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("usage: s6_scene_probe <in_v1.flscn> <out_v2.flscn>")
    var schema_ver = SCENE_SCHEMA_VERSION
    if schema_ver != 2:
        raise Error("M1 contract pending: SCENE_SCHEMA_VERSION == " + String(schema_ver) + ", expected 2")

    var reg = ComponentRegistry.with_builtins()
    var w1 = World()
    var sc = Scene()
    var ents1 = sc.load_flscn_file(String(args[1]), w1, reg)
    if len(ents1) != 1:
        raise Error("expected 1 entity from v1 scene")

    if not sc.save_flscn_file(String(args[2]), w1, reg):
        raise Error("save_flscn_file failed")

    var w2 = World()
    var sc2 = Scene()
    var ents2 = sc2.load_flscn_file(String(args[2]), w2, reg)
    if len(ents2) != 1:
        raise Error("expected 1 entity after v2 reload")
    var out_str = sc2.save_flscn_string(w2, reg)
    if out_str.find("UnknownCustomAi").or_else(-1) < 0 or out_str.find("rogue").or_else(-1) < 0 or out_str.find("12.5").or_else(-1) < 0:
        raise Error("unknown component opaque blob lost during round-trip: " + out_str)
MOJO
    if ! "$MOJO_BIN" build -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror "$scene_probe_src" -o "$scene_probe_bin" >/dev/null 2>&1; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "failed to compile s6_scene_probe.mojo"
        return
    fi

    local scene_out scene_rc=0
    scene_out="$("$scene_probe_bin" "$v1_scene" "${TMPD}/s6_v2_out.flscn" 2>&1)" || scene_rc=$?
    if [[ "$scene_rc" -ne 0 ]]; then
        fail_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler" "Scene v1->v2 opaque blob check failed (crash handler passed): $scene_out"
        return
    fi

    pass_test "t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler"
}

test_t4_s1_author_lit_level_navmesh_save_restart_pie_isolation
test_t4_s2_content_pipeline_glb_flmat_flrig_flprefab_reload
test_t4_s4_headless_mcp_full_game_create_save_package
test_t4_s6_scene_v1_v2_migration_opaque_blob_and_crash_handler

print_summary_and_exit
