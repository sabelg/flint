#!/usr/bin/env bash
# R5 Tier 1 & Tier 2 E2E Suite: Native Pure-Mojo Compressed .mp4 Video Encoder & Muxer

R5_SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R5_PY_VERIFY="${R5_SUITE_DIR}/py_verify.py"
R5_HARNESS_SRC="${R5_SUITE_DIR}/harness_r5_video.mojo"
R5_HARNESS_BIN="${ROOT}/build/e2e_opaque_r1_r7/harness_r5_video"
R5_TMPD=""
R5_STUB_DIR=""
R5_HARNESS_BUILT=0

_r5_ensure_env() {
    if [[ -z "$R5_TMPD" ]]; then
        R5_TMPD="$(r1_r7_make_tmpdir)" || return 1
        R5_STUB_DIR="${R5_TMPD}/no_ext_bin"
        r1_r7_make_no_external_path_bin_dir "$R5_STUB_DIR" || return 1
    fi
}

_r5_ensure_harness() {
    _r5_ensure_env || return 1
    if [[ "$R5_HARNESS_BUILT" -eq 0 ]]; then
        r1_r7_build_mojo "$R5_HARNESS_SRC" "harness_r5_video" || return 1
        R5_HARNESS_BUILT=1
    fi
    return 0
}

_r5_cleanup_env() {
    if [[ -n "${R5_TMPD:-}" && -d "${R5_TMPD}" ]]; then
        rm -rf "${R5_TMPD}"
    fi
    R5_TMPD=""
}

_r5_run_harness_case() {
    local tier_num="$1"
    local case_id="$2"
    _r5_ensure_harness || return 1
    local out
    out="$(
        cd "$ROOT" && \
        PATH="${R5_STUB_DIR}:${PATH}" \
        "$R5_HARNESS_BIN" \
            --tier "$tier_num" \
            --filter "$case_id" \
            --tmp "$R5_TMPD" 2>&1
    )" || {
        echo "$out" >&2
        return 1
    }
    echo "$out" | grep -q "^\[PASS\] ${case_id}"
}

_r5_t1_write_mp4_direct() {
    _r5_run_harness_case 1 "r5_t1_write_mp4_video_pure_mojo_no_ffmpeg" || return 1
    python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/r5_t1_direct.mp4" --min-frames 12 >/dev/null
}

_r5_t1_render_prog_vs_y4m() {
    _r5_run_harness_case 1 "r5_t1_render_programmatic_video_mp4_vs_y4m" || return 1
    python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/r5_t1_cmp.mp4" --compare-y4m "${R5_TMPD}/r5_t1_cmp.y4m" --min-frames 24 >/dev/null
}

_r5_t1_cli_video_render_mp4() {
    _r5_ensure_env || return 1
    local cli_mp4="${R5_TMPD}/cli_launch.mp4"
    local cli_out
    cli_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" video render flint_launch_reel --width 320 --height 180 --fps 24 --frames 24 --mp4 "$cli_mp4")" || return 1
    python3 - "$cli_out" <<'PY' || return 1
import json, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True, doc
assert doc.get("wrote_mp4") is True, doc
assert int(doc.get("mp4_bytes", 0)) > 500, doc
PY
    python3 "$R5_PY_VERIFY" mp4-check "$cli_mp4" --min-frames 24 >/dev/null || return 1

    # Also invoke compiled build/flint-video directly under blocked PATH (no ffmpeg/python/node)
    local video_bin="${ROOT}/build/flint-video"
    [[ -x "$video_bin" ]] || { echo "Missing build/flint-video" >&2; return 1; }
    local noext_mp4="${R5_TMPD}/cli_launch_noext.mp4"
    local bin_out
    bin_out="$(cd "$ROOT" && PATH="${R5_STUB_DIR}:${PATH}" "$video_bin" render flint_launch_reel --width 320 --height 180 --fps 24 --frames 12 --mp4 "$noext_mp4")" || return 1
    python3 - "$bin_out" <<'PY' || return 1
import json, sys
doc = json.loads(sys.argv[1].strip().splitlines()[-1])
assert doc.get("ok") is True and doc.get("wrote_mp4") is True, doc
PY
    python3 "$R5_PY_VERIFY" mp4-check "$noext_mp4" --min-frames 12 >/dev/null
}

_r5_t1_all_presets() {
    _r5_run_harness_case 1 "r5_t1_all_three_presets_mp4" || return 1
    local p
    for p in flint_launch_reel signal_lab_explainer beat_kinetic_card; do
        python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/preset_${p}.mp4" --min-frames 12 >/dev/null || return 1
    done
    return 0
}

_r5_t1_hd_bitrate() {
    _r5_run_harness_case 1 "r5_t1_hd_compressed_bitrate" || return 1
    python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/r5_t1_720p.mp4" --min-frames 36 >/dev/null
}

_r5_t2_odd_dims() {
    _r5_run_harness_case 2 "r5_t2_odd_dimensions_single_frame" || return 1
    python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/r5_t2_odd.mp4" --min-frames 1 >/dev/null
}

_r5_t2_quality_range() {
    _r5_run_harness_case 2 "r5_t2_quality_low_vs_high" || return 1
    python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/r5_t2_q1.mp4" --min-frames 12 >/dev/null || return 1
    python3 "$R5_PY_VERIFY" mp4-check "${R5_TMPD}/r5_t2_q100.mp4" --min-frames 12 >/dev/null
}

_r5_t2_zero_reject() { _r5_run_harness_case 2 "r5_t2_zero_frames_and_zero_dims_reject"; }
_r5_t2_unwritable()  { _r5_run_harness_case 2 "r5_t2_unwritable_output_path"; }

_r5_t2_unknown_preset_cli() {
    _r5_ensure_env || return 1
    local out_mp4="${R5_TMPD}/bad_preset.mp4"
    rm -f "$out_mp4"
    local rc=0
    local cli_out
    cli_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" video render unknown_preset_xyz_r5 --mp4 "$out_mp4" 2>&1)" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        echo "Expected non-zero exit for unknown preset, got exit=0: $cli_out" >&2
        return 1
    fi
    if [[ -f "$out_mp4" ]]; then
        echo "Unexpected output MP4 created for unknown preset: $out_mp4" >&2
        return 1
    fi
    python3 - "$cli_out" <<'PY'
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
assert isinstance(doc, dict), f"Missing JSON error payload in output: {sys.argv[1]!r}"
assert doc.get("ok") is False, f"Expected ok:false for unknown preset, got {doc}"
assert doc.get("wrote_mp4") is not True, f"Expected wrote_mp4 != True for unknown preset, got {doc}"
PY
}

run_tier_r5_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "r5_t1_write_mp4_video_pure_mojo_no_ffmpeg" "write_mp4_video Pure Mojo + mp4-check under blocked PATH" _r5_t1_write_mp4_direct
        r1_r7_run_case "r5_t1_render_programmatic_video_mp4_vs_y4m" "render_programmatic_video wrote_mp4==True & mp4_bytes << y4m_bytes" _r5_t1_render_prog_vs_y4m
        r1_r7_run_case "r5_t1_cli_flint_video_render_mp4_no_ffmpeg" "flint video render flint_launch_reel --mp4 under blocked PATH" _r5_t1_cli_video_render_mp4
        r1_r7_run_case "r5_t1_all_three_presets_mp4" "All 3 video presets emit valid ISO BMFF .mp4" _r5_t1_all_presets
        r1_r7_run_case "r5_t1_hd_compressed_bitrate" "720p multi-frame compressed MP4 bitrate check" _r5_t1_hd_bitrate
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "r5_t2_odd_dimensions_single_frame" "Odd dimensions (321x181) single-frame .mp4" _r5_t2_odd_dims
        r1_r7_run_case "r5_t2_quality_low_vs_high" "quality=1 vs quality=100 valid ISO BMFF & size ordering" _r5_t2_quality_range
        r1_r7_run_case "r5_t2_zero_frames_and_zero_dims_reject" "0 frames / 0x0 dimensions -> (False, 0)" _r5_t2_zero_reject
        r1_r7_run_case "r5_t2_unwritable_output_path" "Unwritable output path -> (False, 0)" _r5_t2_unwritable
        r1_r7_run_case "r5_t2_unknown_preset_cli_error" "Unknown preset in flint video render -> ok:false" _r5_t2_unknown_preset_cli
    fi
    _r5_cleanup_env
}
