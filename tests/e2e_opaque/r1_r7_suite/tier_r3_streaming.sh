#!/usr/bin/env bash
# R3 Tier 1 & Tier 2 E2E Suite: OGC 3D Tiles SSE Streaming, vmesh GPU Culling & ScalableRenderer.remove_mesh

R3_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R3_PY_VERIFY="${R3_SUITE_DIR}/py_verify.py"
R3_HARNESS_SRC="${R3_SUITE_DIR}/harness_r3_streaming.mojo"
R3_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_r3_streaming"
R3_TMPD=""
R3_TS_NESTED=""
R3_TS_REAL=""
R3_TS_CYCLE=""
R3_HARNESS_BUILT=0

_r3_ensure_env() {
    if [[ -z "$R3_TMPD" ]]; then
        R3_TMPD="$(r1_r7_make_tmpdir)" || return 1
        mkdir -p "${R3_TMPD}/nested" "${R3_TMPD}/real" "${R3_TMPD}/cycle" || return 1
        local b3dm_a="${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm"
        local b3dm_b="${ROOT}/tests/fixtures/yokohama/b3dm/naka_data654.b3dm"
        local manifest="${ROOT}/tests/fixtures/yokohama/manifest.json"
        python3 "$R3_PY_VERIFY" gen-tileset "${R3_TMPD}/nested" --tile-a "$b3dm_a" --tile-b "$b3dm_b" --nested >/dev/null || return 1
        python3 "$R3_PY_VERIFY" gen-tileset "${R3_TMPD}/real" --from-manifest "$manifest" >/dev/null || return 1
        python3 "$R3_PY_VERIFY" gen-tileset "${R3_TMPD}/cycle" --cycle >/dev/null || return 1
        R3_TS_NESTED="${R3_TMPD}/nested/tileset.json"
        R3_TS_REAL="${R3_TMPD}/real/tileset.json"
        R3_TS_CYCLE="${R3_TMPD}/cycle/tileset.json"
    fi
}

_r3_ensure_harness() {
    _r3_ensure_env || return 1
    if [[ "$R3_HARNESS_BUILT" -eq 0 ]]; then
        r1_r7_build_mojo "$R3_HARNESS_SRC" "harness_r3_streaming" || return 1
        R3_HARNESS_BUILT=1
    fi
    return 0
}

_r3_cleanup_env() {
    if [[ -n "${R3_TMPD:-}" && -d "${R3_TMPD}" ]]; then
        rm -rf "${R3_TMPD}"
    fi
    R3_TMPD=""
}

_r3_run_harness_case() {
    local tier_num="$1"
    local case_id="$2"
    _r3_ensure_harness || return 1
    local out
    out="$(
        cd "$ROOT" && \
        FLINT_HEADLESS=1 \
        "$R3_HARNESS_BIN" \
            --tier "$tier_num" \
            --filter "$case_id" \
            --tmp "$R3_TMPD" \
            --tileset-nested "$R3_TS_NESTED" \
            --tileset-real "$R3_TS_REAL" \
            --tileset-cycle "$R3_TS_CYCLE" 2>&1
    )" || {
        echo "$out" >&2
        return 1
    }
    echo "$out" | grep -q "^\[PASS\] ${case_id}"
}

_r3_t1_parse_hierarchy()   { _r3_run_harness_case 1 "r3_t1_parse_3dtiles_hierarchy"; }
_r3_t1_sse_near_far()      { _r3_run_harness_case 1 "r3_t1_select_3dtiles_sse_near_vs_far"; }
_r3_t1_stage3d_tileset()   { _r3_run_harness_case 1 "r3_t1_stage3d_add_3dtiles_dynamic_stream"; }
_r3_t1_vmesh_stage3d()     { _r3_run_harness_case 1 "r3_t1_virtual_cluster_uv_mat_flvm_stage3d"; }
_r3_t1_remove_mesh()       { _r3_run_harness_case 1 "r3_t1_scalable_renderer_remove_mesh"; }

_r3_t2_budget_eviction()   { _r3_run_harness_case 2 "r3_t2_budget_eviction_max_resident_1"; }
_r3_t2_sse_extremes()      { _r3_run_harness_case 2 "r3_t2_sse_threshold_extremes"; }
_r3_t2_cycle_missing()     { _r3_run_harness_case 2 "r3_t2_cyclic_and_missing_nested_tileset"; }
_r3_t2_malformed_missing() { _r3_run_harness_case 2 "r3_t2_malformed_json_and_missing_flvm"; }
_r3_t2_remove_invalid()    { _r3_run_harness_case 2 "r3_t2_remove_mesh_invalid_and_double"; }

_r3_t1_cli_vmesh_presets() {
    _r3_ensure_env || return 1
    local out_flvm="${R3_TMPD}/mounting_plate.flvm"
    rm -f "$out_flvm"
    local cli_out
    cli_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" vmesh build mounting_plate --out "$out_flvm")" || return 1
    python3 - "$cli_out" "$out_flvm" <<'PY' || return 1
import json, pathlib, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
assert doc.get("source") == "cad:mounting_plate", doc
assert doc.get("wrote_flvm") is True, doc
p = pathlib.Path(sys.argv[2])
assert p.is_file() and p.stat().st_size > 100, f"Missing/empty .flvm: {p}"
PY

    local vmesh_bin="${ROOT}/build/flint-vmesh"
    [[ -x "$vmesh_bin" ]] || { echo "Missing build/flint-vmesh" >&2; return 1; }
    local pipe_out
    pipe_out="$(cd "$ROOT" && "$vmesh_bin" build flanged_pipe)" || return 1
    python3 - "$pipe_out" <<'PY'
import json, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
assert doc.get("source") == "cad:flanged_pipe", doc
PY
}

_r3_t2_cli_vmesh_unknown_reject() {
    _r3_ensure_env || return 1
    local rc=0
    local cli_out
    cli_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" vmesh build unknown_preset_xyz 2>&1)" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        echo "Expected non-zero exit for unknown vmesh preset via flint_cli.py, got 0: $cli_out" >&2
        return 1
    fi
    python3 - "$cli_out" <<'PY' || return 1
import json, sys
doc = None
for ln in reversed(sys.argv[1].splitlines()):
    s = ln.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            doc = json.loads(s)
            break
        except json.JSONDecodeError:
            continue
assert isinstance(doc, dict) and doc.get("ok") is False, f"Expected ok:false JSON, got {sys.argv[1]!r}"
PY

    local vmesh_bin="${ROOT}/build/flint-vmesh"
    [[ -x "$vmesh_bin" ]] || { echo "Missing build/flint-vmesh" >&2; return 1; }
    local bad_src
    for bad_src in "unknown_preset_xyz" "/nonexistent/mesh.obj"; do
        rc=0
        local bin_out
        bin_out="$(cd "$ROOT" && "$vmesh_bin" build "$bad_src" 2>&1)" || rc=$?
        if [[ "$rc" -eq 0 ]]; then
            echo "Expected non-zero exit for flint-vmesh build ${bad_src}, got 0: $bin_out" >&2
            return 1
        fi
        python3 - "$bin_out" "$bad_src" <<'PY' || return 1
import json, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is False, f"Expected ok:false for {sys.argv[2]}, got {doc}"
PY
    done
    return 0
}

run_tier_r3_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "r3_t1_parse_3dtiles_hierarchy" "parse_3dtiles_tileset hierarchy (box/sphere/region, ADD/REPLACE, transform, nested)" _r3_t1_parse_hierarchy
        r1_r7_run_case "r3_t1_select_3dtiles_sse_near_vs_far" "select_3dtiles_sse near vs far LOD selection" _r3_t1_sse_near_far
        r1_r7_run_case "r3_t1_stage3d_add_3dtiles_dynamic_stream" "Stage3D.add_3dtiles_tileset dynamic load/evict across camera move" _r3_t1_stage3d_tileset
        r1_r7_run_case "r3_t1_virtual_cluster_uv_mat_flvm_stage3d" "VirtualCluster UV/material_id + .flvm + Stage3D.add_virtual_mesh capture" _r3_t1_vmesh_stage3d
        r1_r7_run_case "r3_t1_scalable_renderer_remove_mesh" "ScalableRenderer.remove_mesh clean unload" _r3_t1_remove_mesh
        r1_r7_run_case "r3_t1_cli_vmesh_presets" "flint vmesh build mounting_plate & flanged_pipe succeed with ok:true" _r3_t1_cli_vmesh_presets
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "r3_t2_budget_eviction_max_resident_1" "max_resident_tiles=1 & tight budget_bytes eviction sweep" _r3_t2_budget_eviction
        r1_r7_run_case "r3_t2_sse_threshold_extremes" "sse_threshold_px extremes (0.01 vs 10000.0)" _r3_t2_sse_extremes
        r1_r7_run_case "r3_t2_cyclic_and_missing_nested_tileset" "Cyclic & missing nested tileset.json graceful handling" _r3_t2_cycle_missing
        r1_r7_run_case "r3_t2_malformed_json_and_missing_flvm" "Malformed tileset.json / missing .flvm returns -1" _r3_t2_malformed_missing
        r1_r7_run_case "r3_t2_remove_mesh_invalid_and_double" "remove_mesh(-1) & double-remove return False" _r3_t2_remove_invalid
        r1_r7_run_case "r3_t2_cli_vmesh_unknown_reject" "flint vmesh build rejects unknown presets and missing non-.glb paths" _r3_t2_cli_vmesh_unknown_reject
    fi
    _r3_cleanup_env
}
