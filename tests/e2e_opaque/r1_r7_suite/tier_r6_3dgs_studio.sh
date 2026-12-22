#!/usr/bin/env bash
# Tier 1 & Tier 2 E2E tests for R6: 3D Gaussian Splatting (3DGS) & Flint Studio CC0 Hero Library.

_R6_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_R6_HARNESS_SRC="${_R6_SUITE_DIR}/harness_r6_3dgs_studio.mojo"
_R6_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_r6_3dgs_studio"
_R6_TMPD=""
_R6_HARNESS_BUILT=0

_r6_ensure_env() {
    if [[ -z "${_R6_TMPD}" ]]; then
        _R6_TMPD="$(r1_r7_make_tmpdir)" || return 1
    fi
    return 0
}

_r6_ensure_harness() {
    _r6_ensure_env || return 1
    if [[ "${_R6_HARNESS_BUILT}" -eq 0 ]]; then
        r1_r7_build_mojo "${_R6_HARNESS_SRC}" "harness_r6_3dgs_studio" || return 1
        _R6_HARNESS_BUILT=1
    fi
    return 0
}

_r6_cleanup_env() {
    if [[ -n "${_R6_TMPD:-}" && -d "${_R6_TMPD}" ]]; then
        rm -rf "${_R6_TMPD}"
    fi
    _R6_TMPD=""
}

_r6_t1_parse_ply() {
    _r6_ensure_harness || return 1
    python3 "${PY_VERIFY}" gen-ply-3dgs "${_R6_TMPD}/gs_bin.ply" --count 64 || return 1
    python3 "${PY_VERIFY}" gen-ply-3dgs "${_R6_TMPD}/gs_asc.ply" --ascii --count 64 || return 1
    "$_R6_HARNESS_BIN" t1_parse_ply "${_R6_TMPD}/gs_bin.ply" "${_R6_TMPD}/gs_asc.ply" 64
}

_r6_t1_parse_splat() {
    _r6_ensure_harness || return 1
    python3 "${PY_VERIFY}" gen-splat-3dgs "${_R6_TMPD}/gs_test.splat" --count 64 || return 1
    "$_R6_HARNESS_BIN" t1_parse_splat "${_R6_TMPD}/gs_test.splat" 64
}

_r6_t1_stage_depth_sort() {
    _r6_ensure_harness || return 1
    python3 "${PY_VERIFY}" gen-ply-3dgs "${_R6_TMPD}/gs_clusters.ply" --count 64 --two-clusters || return 1
    "$_R6_HARNESS_BIN" t1_stage_splats_depth_sort "${_R6_TMPD}/gs_clusters.ply" "${_R6_TMPD}/gs_front.png" "${_R6_TMPD}/gs_back.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R6_TMPD}/gs_front.png" --min-nonblack-frac 0.05 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_R6_TMPD}/gs_back.png" --min-nonblack-frac 0.05 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-diff "${_R6_TMPD}/gs_front.png" "${_R6_TMPD}/gs_back.png" --min-mean-abs-diff 1.0
}

_r6_t1_web_3dgs_export() {
    _r6_ensure_env || return 1
    local html="${_R6_TMPD}/parity_3dgs.html"
    bash "${ROOT}/tools/flint.sh" sketch "${_R6_SUITE_DIR}/sketch_r4_r6_parity.mojo" \
        --web-hosted --out "$html" || return 1
    python3 - "$html" <<'PY' || return 1
import json
import re
import sys

html = open(sys.argv[1], "r", encoding="utf-8").read()
m = re.search(r'<script\b[^>]*id=["\']flint-meta["\'][^>]*>(.*?)</script>', html, re.S)
assert m, "missing flint-meta in 3DGS web-hosted export"
meta = json.loads(m.group(1))
splats = meta.get("gaussian_splats") or meta.get("splats_3dgs") or meta.get("splats")
assert splats is not None and len(splats) > 0, f"missing non-empty 3DGS payload in .meta.json keys={list(meta.keys())}"
print("[r6] web .meta.json 3DGS splat entries:", len(splats))
PY
    python3 "${PY_VERIFY}" chrome-check "$html" --backend auto --screenshot "${_R6_TMPD}/web_3dgs.png" --wait-ms 1500 || return 1
    python3 "${PY_VERIFY}" png-check "${_R6_TMPD}/web_3dgs.png" --min-nonblack-frac 0.05 --min-std 2.0
}

_r6_t1_hero_and_studio_smoke() {
    _r6_ensure_harness || return 1
    "$_R6_HARNESS_BIN" t1_hero_library || return 1
    bash "${ROOT}/tools/flint.sh" studio --headless-smoke --out "${_R6_TMPD}/studio_smoke.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_R6_TMPD}/studio_smoke.png" --min-nonblack-frac 0.05 --min-std 2.0
}

_r6_t2_sh_degrees() {
    _r6_ensure_harness || return 1
    python3 "${PY_VERIFY}" gen-ply-3dgs "${_R6_TMPD}/gs_sh.ply" --count 32 || return 1
    "$_R6_HARNESS_BIN" t2_sh_degrees "${_R6_TMPD}/gs_sh.ply"
}

_r6_t2_invalid_splat_files() {
    _r6_ensure_harness || return 1
    "$_R6_HARNESS_BIN" t2_invalid_splat_files "${_R6_TMPD}"
}

_r6_t2_degenerate_splats() {
    _r6_ensure_harness || return 1
    "$_R6_HARNESS_BIN" t2_degenerate_splats
}

_r6_t2_hero_search_bounds() {
    _r6_ensure_harness || return 1
    "$_R6_HARNESS_BIN" t2_hero_search_bounds
}

_r6_t2_hero_unknown_id() {
    _r6_ensure_harness || return 1
    "$_R6_HARNESS_BIN" t2_hero_unknown_id
}

run_tier_r6_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "R6-T1-01" "parse_3dgs_ply binary & ASCII INRIA .ply" \
            _r6_t1_parse_ply
        r1_r7_run_case "R6-T1-02" "parse_3dgs_splat 32-byte .splat format" \
            _r6_t1_parse_splat
        r1_r7_run_case "R6-T1-03" "Stage3D.load_splats & add_gaussian_splats depth-sort ordering" \
            _r6_t1_stage_depth_sort
        r1_r7_run_case "R6-T1-04" "3DGS web-hosted export (.meta.json splats + Chrome non-blank canvas)" \
            _r6_t1_web_3dgs_export
        r1_r7_run_case "R6-T1-05" "CC0 Hero Library (prop/foliage/material) + Studio --headless-smoke" \
            _r6_t1_hero_and_studio_smoke
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "R6-T2-01" "max_sh_degree boundary (0, 1, 2, 3)" \
            _r6_t2_sh_degrees
        r1_r7_run_case "R6-T2-02" "Empty, missing & malformed .ply/.splat graceful rejection" \
            _r6_t2_invalid_splat_files
        r1_r7_run_case "R6-T2-03" "Degenerate Gaussian attributes (zero scale, opacity 0/1, zero quat)" \
            _r6_t2_degenerate_splats
        r1_r7_run_case "R6-T2-04" "search_hero_library empty query, unknown category & case-insensitive" \
            _r6_t2_hero_search_bounds
        r1_r7_run_case "R6-T2-05" "instantiate_hero_asset unknown ID returns False without corrupting state" \
            _r6_t2_hero_unknown_id
    else
        echo "[tier_r6_3dgs_studio] Unknown tier: $tier" >&2
        _r6_cleanup_env
        return 1
    fi
    _r6_cleanup_env
}
