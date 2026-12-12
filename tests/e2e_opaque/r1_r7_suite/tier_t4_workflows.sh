#!/usr/bin/env bash
# Tier 4 Real-World Application Workflows (all 5 end-to-end scenarios across R1-R7).

_T4_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_T4_HARNESS_SRC="${_T4_SUITE_DIR}/harness_t3_t4_combos.mojo"
_T4_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_t3_t4_combos"
_T4_TMPD=""
_T4_HDR=""
_T4_HARNESS_BUILT=0

_t4_pick_hdr() {
    local candidate
    for candidate in \
        "${ROOT}/build/crown-surfaces/belfast_sunset_puresky.hdr" \
        "${ROOT}/build/alder-pass/overlook/sky.hdr" \
        "${ROOT}/build/crown-surfaces/industrial_sunset_02_puresky.hdr"; do
        if [[ -f "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    find "${ROOT}/build" -maxdepth 4 -type f -name "*.hdr" 2>/dev/null | head -n 1
}

_t4_ensure_env() {
    if [[ -z "${_T4_TMPD}" ]]; then
        _T4_TMPD="$(r1_r7_make_tmpdir)" || return 1
    fi
    return 0
}

_t4_ensure_hdr() {
    if [[ -z "${_T4_HDR}" ]]; then
        _T4_HDR="$(_t4_pick_hdr)" || return 1
        if [[ -z "${_T4_HDR}" || ! -f "${_T4_HDR}" ]]; then
            echo "[tier_t4_workflows] ERROR: No .hdr file found under ${ROOT}/build" >&2
            _T4_HDR=""
            return 1
        fi
    fi
    return 0
}

_t4_ensure_harness() {
    _t4_ensure_env || return 1
    if [[ "${_T4_HARNESS_BUILT}" -eq 0 ]]; then
        r1_r7_build_mojo "${_T4_HARNESS_SRC}" "harness_t3_t4_combos" || return 1
        _T4_HARNESS_BUILT=1
    fi
    return 0
}

_t4_cleanup_env() {
    if [[ -n "${_T4_TMPD:-}" && -d "${_T4_TMPD}" ]]; then
        rm -rf "${_T4_TMPD}"
    fi
    _T4_TMPD=""
}

_t4_s1_yokohama_waterfront() {
    _t4_ensure_harness || return 1
    _t4_ensure_hdr || return 1
    local tdir="${_T4_TMPD}/t4_s1_yokohama_tiles"
    python3 "${PY_VERIFY}" gen-tileset "$tdir" \
        --tile-a "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm" \
        --tile-b "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data713.b3dm" \
        --nested || return 1
    # Stage and register the large nishi_data7.b3dm tile in tileset.json
    cp -f "${ROOT}/tests/fixtures/yokohama/b3dm/nishi_data7.b3dm" "${tdir}/nishi_data7.b3dm" || return 1
    python3 - "${tdir}/tileset.json" <<'PY' || return 1
import json
import sys

p = sys.argv[1]
doc = json.loads(open(p, "r", encoding="utf-8").read())
root = doc.setdefault("root", {})
children = root.setdefault("children", [])
children.append({
    "boundingVolume": {"box": [80.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0]},
    "geometricError": 10.0,
    "refine": "ADD",
    "content": {"uri": "nishi_data7.b3dm"},
})
with open(p, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)
PY
    "$_T4_HARNESS_BIN" t4_s1_yokohama_waterfront "${tdir}/tileset.json" "$_T4_HDR" \
        "${_T4_TMPD}/s1_raster.png" "${_T4_TMPD}/s1_pt.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s1_raster.png" --min-nonblack-frac 0.20 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s1_pt.png" --min-nonblack-frac 0.20 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" png-diff "${_T4_TMPD}/s1_raster.png" "${_T4_TMPD}/s1_pt.png" --min-mean-abs-diff 0.25
}

_t4_s2_web_hosted_showcase() {
    _t4_ensure_env || return 1
    local html="${_T4_TMPD}/s2_showcase.html"
    bash "${ROOT}/tools/flint.sh" sketch "${_T4_SUITE_DIR}/sketch_r4_r6_parity.mojo" --web-hosted --out "$html" || return 1
    node --check "${ROOT}/tools/sketch_webgpu.js" || return 1
    python3 - "$html" <<'PY' || return 1
import json
import re
import sys

html = open(sys.argv[1], "r", encoding="utf-8").read()
m = re.search(r'<script\b[^>]*id=["\']flint-meta["\'][^>]*>(.*?)</script>', html, re.S)
assert m, "missing flint-meta"
meta = json.loads(m.group(1))
assert len(meta.get("custom_shaders") or []) >= 2, "expected >=2 custom_shaders"
assert len(meta.get("image_effects") or []) >= 1, "expected >=1 image_effects"
assert meta.get("camera_spline"), "expected camera_spline"
assert (meta.get("lookdev") or {}).get("water", {}).get("enabled") is True, "expected water enabled"
assert (meta.get("lookdev") or {}).get("bloom", {}).get("enabled") is True, "expected bloom enabled"
splats = meta.get("gaussian_splats") or meta.get("splats_3dgs") or meta.get("splats")
assert splats and len(splats) > 0, "expected 3DGS splats in .meta.json"
PY
    python3 "${PY_VERIFY}" chrome-check "$html" --backend auto --screenshot "${_T4_TMPD}/s2_auto.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s2_auto.png" --min-nonblack-frac 0.05 --min-std 2.0 || return 1
    python3 "${PY_VERIFY}" chrome-check "$html" --backend webgl2 --screenshot "${_T4_TMPD}/s2_webgl2.png" --wait-ms 1500 --check-spline || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s2_webgl2.png" --min-nonblack-frac 0.05 --min-std 2.0
}

_t4_s3_1080p_mp4_zero_ffmpeg() {
    _t4_ensure_harness || return 1
    local no_ext="${_T4_TMPD}/no_ext_bin_s3"
    r1_r7_make_no_external_path_bin_dir "$no_ext" || return 1

    # 1. Library API path: 96 frames (4s @ 24fps) at 1920x1080 with ffmpeg blocked
    PATH="${no_ext}:${PATH}" "$_T4_HARNESS_BIN" t4_s3_1080p_mp4 "${_T4_TMPD}/s3_1080p.mp4" "${_T4_TMPD}/s3_1080p.y4m" || return 1
    python3 "${PY_VERIFY}" mp4-check "${_T4_TMPD}/s3_1080p.mp4" \
        --min-bytes 100000 --max-bytes 25000000 --min-frames 96 --compare-y4m "${_T4_TMPD}/s3_1080p.y4m" || return 1

    # 2. CLI path: build flint-video first, then invoke the binary directly with ffmpeg blocked on PATH
    python3 "${ROOT}/tools/flint_cli.py" video presets >/dev/null || return 1
    local video_json
    video_json="$(PATH="${no_ext}:${PATH}" "${ROOT}/build/flint-video" render flint_launch_reel \
        --width 1920 --height 1080 --fps 24 --frames 72 --mp4 "${_T4_TMPD}/s3_cli_1080p.mp4")" || return 1
    echo "$video_json"
    python3 - "$video_json" <<'PY' || return 1
import json
import sys

lines = [ln.strip() for ln in sys.argv[1].splitlines() if ln.strip()]
assert lines, "empty flint-video output"
payload = json.loads(lines[-1])
assert payload.get("ok") is True, payload
assert payload.get("wrote_mp4") is True, payload
assert int(payload.get("frames_rendered", 0)) == 72, payload
PY
    python3 "${PY_VERIFY}" mp4-check "${_T4_TMPD}/s3_cli_1080p.mp4" \
        --min-bytes 100000 --max-bytes 25000000 --min-frames 72 --compare-y4m "${_T4_TMPD}/s3_1080p.y4m"
}

_t4_s4_studio_hero_3dgs() {
    _t4_ensure_harness || return 1
    bash "${ROOT}/tools/flint.sh" studio --headless-smoke --out "${_T4_TMPD}/s4_studio_smoke.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s4_studio_smoke.png" --min-nonblack-frac 0.05 --min-std 2.0 || return 1

    python3 "${PY_VERIFY}" gen-ply-3dgs "${_T4_TMPD}/s4_scene.ply" --count 64 --two-clusters || return 1
    python3 "${PY_VERIFY}" gen-splat-3dgs "${_T4_TMPD}/s4_scene.splat" --count 48 --two-clusters || return 1
    "$_T4_HARNESS_BIN" t4_s4_studio_hero_3dgs "${_T4_TMPD}/s4_scene.ply" "${_T4_TMPD}/s4_scene.splat" "${_T4_TMPD}/s4_hero_3dgs.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s4_hero_3dgs.png" --min-nonblack-frac 0.05 --min-std 1.5
}

_t4_s5_tiles_vmesh_flythrough_gate() {
    _t4_ensure_harness || return 1
    local tdir="${_T4_TMPD}/t4_s5_tiles"
    python3 "${PY_VERIFY}" gen-tileset "$tdir" \
        --tile-a "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data660.b3dm" \
        --tile-b "${ROOT}/tests/fixtures/yokohama/b3dm/naka_data713.b3dm" \
        --nested || return 1
    "$_T4_HARNESS_BIN" t4_s5_tiles_vmesh_flythrough "${tdir}/tileset.json" "${_T4_TMPD}/s5_world.flvm" \
        "${_T4_TMPD}/s5_near.png" "${_T4_TMPD}/s5_far.png" || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s5_near.png" --min-nonblack-frac 0.05 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-check "${_T4_TMPD}/s5_far.png" --min-nonblack-frac 0.05 --min-std 1.5 || return 1
    python3 "${PY_VERIFY}" png-diff "${_T4_TMPD}/s5_near.png" "${_T4_TMPD}/s5_far.png" --min-mean-abs-diff 0.5 || return 1

    bash "${ROOT}/tools/flint.sh" test --check-orphans || return 1
    bash "${ROOT}/tools/sync_from_deepsong.sh" --verify || return 1
    local tracked_build
    tracked_build="$(git -C "${ROOT}" ls-files build/)" || return 1
    if [[ -n "$tracked_build" ]]; then
        echo "[tier_t4_workflows] ERROR: build/ files tracked in git: $tracked_build" >&2
        return 1
    fi
    return 0
}

run_tier4_tests() {
    r1_r7_run_case "T4-01" "Yokohama PLATEAU multi-tile (.b3dm) + OGC tileset + HDRI + clouds + water + PT vs raster" \
        _t4_s1_yokohama_waterfront
    r1_r7_run_case "T4-02" "Web-hosted parity (WPO + ImageEffect + Spline + Water + 5-mip Bloom + 3DGS) Node & Chrome" \
        _t4_s2_web_hosted_showcase
    r1_r7_run_case "T4-03" "Native 1080p multi-second .mp4 render (zero ffmpeg) ISO BMFF & compression vs .y4m" \
        _t4_s3_1080p_mp4_zero_ffmpeg
    r1_r7_run_case "T4-04" "Flint Studio CC0 Hero Library + 3DGS (.ply/.splat) + lookdev assembly" \
        _t4_s4_studio_hero_3dgs
    r1_r7_run_case "T4-05" "OGC 3D Tiles + vmesh flythrough + --check-orphans + sync verify + git build/ clean" \
        _t4_s5_tiles_vmesh_flythrough_gate
    _t4_cleanup_env
}
