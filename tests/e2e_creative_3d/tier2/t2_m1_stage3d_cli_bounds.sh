#!/usr/bin/env bash
# PHASES: m1
# Tier 2 Boundary & Negative E2E Suite: Stage3D CLI & Headless Viewport Bounds (Area A1)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${ROOT}/tests/e2e_creative_3d/common/creative_helpers.sh"

make_isolated_tmp "flint_t2_m1_cli"
if ! resolve_mojo_env; then
    record_case_fail "m1_cli_toolchain" "resolve_mojo_env failed"
    print_creative_summary
fi

# Build (or reuse fresh) examples/sketches/01_hello_stage.mojo -> SKETCH01_BIN
SKETCH01_SRC="${ROOT}/examples/sketches/01_hello_stage.mojo"
SKETCH01_BIN="${ROOT}/build/flint-sketch-01"
if [[ ! -x "$SKETCH01_BIN" || "$SKETCH01_SRC" -nt "$SKETCH01_BIN" ]]; then
    SKETCH01_BIN="${TMPD}/bin/flint-sketch-01"
    if ! timeout -k 5 180 "$MOJO_BIN" build "$SKETCH01_SRC" \
        -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror \
        -o "$SKETCH01_BIN" >"${TMPD}/sketch01.compile.log" 2>&1; then
        record_case_fail "m1_cli_build_sketch01" "failed compiling 01_hello_stage.mojo"
        print_creative_summary
    fi
fi

# ---------------------------------------------------------------------------
# Case 1: Invalid --out paths (existing directory, unwritable /proc), dangling --out, nested --out
# ---------------------------------------------------------------------------
case_invalid_dangling_and_nested_out_paths() {
    local dir_target="${TMPD}/existing_dir_target"
    local ws_dangling="${TMPD}/ws_dangling"
    local nested_out="${TMPD}/nested/deep/dir/custom_shot.png"
    mkdir -p "$dir_target" "$ws_dangling"

    # 1a. --out pointing to an existing directory must not crash or corrupt directory
    local rc_dir=0
    timeout -k 5 120 "$SKETCH01_BIN" --shots --out "$dir_target" >"${TMPD}/out_dir.log" 2>&1 || rc_dir=$?
    if [[ "$rc_dir" -ge 128 || "$rc_dir" -eq 124 || ! -d "$dir_target" ]]; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "crashed or corrupted existing directory target (rc=${rc_dir})"
        return
    fi

    # 1b. --out pointing to unwritable /proc path must not crash/SIGSEGV
    local rc_proc=0
    timeout -k 5 120 "$SKETCH01_BIN" --shots --out "/proc/nonexistent_flint_e2e/shot.png" >"${TMPD}/out_proc.log" 2>&1 || rc_proc=$?
    if [[ "$rc_proc" -ge 128 || "$rc_proc" -eq 124 ]]; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "crashed on unwritable /proc path (rc=${rc_proc})"
        return
    fi

    # 1c. Dangling --out at end of argv without a value must fall back gracefully to default shot path
    local rc_dang=0
    (cd "$ws_dangling" && timeout -k 5 120 "$SKETCH01_BIN" --shots --out) >"${TMPD}/out_dang.log" 2>&1 || rc_dang=$?
    if [[ "$rc_dang" -ne 0 ]]; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "dangling --out failed (rc=${rc_dang})"
        return
    fi
    if [[ ! -s "${ws_dangling}/build/shots/flint_sketch.png" ]]; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "dangling --out did not produce fallback build/shots/flint_sketch.png"
        return
    fi
    if ! validate_png_non_blank "${ws_dangling}/build/shots/flint_sketch.png" 64 64 4 --ignore-alpha --min-variance 1.0 >/dev/null 2>&1; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "dangling --out fallback PNG failed non-blank validation"
        return
    fi

    # 1d. Valid nested --out creates missing parent directories and writes valid non-blank PNG
    local rc_nested=0
    timeout -k 5 120 "$SKETCH01_BIN" --shots --out "$nested_out" >"${TMPD}/out_nested.log" 2>&1 || rc_nested=$?
    if [[ "$rc_nested" -ne 0 ]]; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "nested --out failed (rc=${rc_nested})"
        return
    fi
    if ! validate_png_non_blank "$nested_out" 64 64 4 --ignore-alpha --min-variance 1.0 >/dev/null 2>&1; then
        record_case_fail "m1_cli_invalid_dangling_and_nested_out" "nested --out PNG failed non-blank validation"
        return
    fi

    record_case_pass "m1_cli_invalid_dangling_and_nested_out"
}

# ---------------------------------------------------------------------------
# Case 2: Zero-area viewport (width=0, height=0) & minimal max_frames=1 guard
# ---------------------------------------------------------------------------
case_zero_viewport_and_max_frames_1() {
    local tiny_src="${TMPD}/tiny_viewport_sketch.mojo"
    local tiny_bin="${TMPD}/bin/tiny_viewport_sketch"
    local tiny_png="${TMPD}/tiny_shot.png"

    cat >"$tiny_src" <<'MOJO'
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.sketch import Stage3D, StageMaterial

def main():
    var stage = Stage3D("Tiny Viewport CLI", width=0, height=0, mood="neon_rain", headless=True)
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(1.2, 0.2, 1.2), bevel=0.03)
    var floor_m = mb^.finish()
    var mb2 = MeshBuilder()
    mb2.add_ellipsoid(Vec3(), Vec3(0.55, 0.55, 0.55), rings=14, segments=22)
    var orb_m = mb2^.finish()
    _ = stage.add(floor_m, StageMaterial.pbr(Vec3(0.35, 0.35, 0.42), roughness=0.5), pos=Vec3(0.0, -0.4, 0.0))
    _ = stage.add(orb_m, StageMaterial.emissive(Vec3(0.2, 0.85, 1.0), intensity=5.0), pos=Vec3(0.0, 0.5, 0.0))
    _ = stage.point_light(Vec3(1.5, 2.5, 1.5), Vec3(1.0, 0.4, 0.7), intensity=15.0, radius=10.0)
    stage.frame_all()
    stage.run(max_frames=1)
    stage.app.shutdown()
MOJO

    if ! timeout -k 5 180 "$MOJO_BIN" build "$tiny_src" \
        -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror \
        -o "$tiny_bin" >"${TMPD}/tiny.compile.log" 2>&1; then
        record_case_fail "m1_cli_zero_viewport_and_max_frames_1" "failed compiling tiny_viewport_sketch.mojo"
        return
    fi

    # 2a. Plain max_frames=1 run exits cleanly
    local rc_run=0
    timeout -k 5 120 "$tiny_bin" >"${TMPD}/tiny_run.log" 2>&1 || rc_run=$?
    if [[ "$rc_run" -ne 0 ]]; then
        record_case_fail "m1_cli_zero_viewport_and_max_frames_1" "max_frames=1 headless run failed (rc=${rc_run})"
        return
    fi

    # 2b. --shots --out on width=0, height=0 clamps >= 64x64 and writes valid non-blank PNG
    local rc_shot=0
    timeout -k 5 120 "$tiny_bin" --shots --out "$tiny_png" >"${TMPD}/tiny_shot.log" 2>&1 || rc_shot=$?
    if [[ "$rc_shot" -ne 0 ]]; then
        record_case_fail "m1_cli_zero_viewport_and_max_frames_1" "--shots on width=0,height=0 failed (rc=${rc_shot})"
        return
    fi
    if ! validate_png_non_blank "$tiny_png" 64 64 4 --ignore-alpha --min-variance 1.0 >/dev/null 2>&1; then
        record_case_fail "m1_cli_zero_viewport_and_max_frames_1" "clamped viewport shot failed >=64x64 non-blank PNG check"
        return
    fi

    record_case_pass "m1_cli_zero_viewport_and_max_frames_1"
}

# ---------------------------------------------------------------------------
# Case 3: Headless env isolation (empty DISPLAY/WAYLAND_DISPLAY/FLINT_BACKEND + FLINT_HEADLESS=1)
# ---------------------------------------------------------------------------
case_headless_env_isolation_and_smoke() {
    local smoke_png="${TMPD}/smoke_isolated.png"
    local rc_smoke=0
    DISPLAY="" WAYLAND_DISPLAY="" FLINT_BACKEND="" FLINT_HEADLESS=1 \
        timeout -k 5 120 "$SKETCH01_BIN" --headless-smoke --out "$smoke_png" \
        >"${TMPD}/smoke_iso.log" 2>&1 || rc_smoke=$?
    if [[ "$rc_smoke" -ne 0 ]]; then
        record_case_fail "m1_cli_headless_env_isolation_and_smoke" "headless env smoke failed (rc=${rc_smoke})"
        return
    fi
    if ! validate_png_non_blank "$smoke_png" 1280 720 4 --ignore-alpha --min-variance 1.0 >/dev/null 2>&1; then
        record_case_fail "m1_cli_headless_env_isolation_and_smoke" "isolated headless smoke PNG failed 1280x720 non-blank check"
        return
    fi
    record_case_pass "m1_cli_headless_env_isolation_and_smoke"
}

case_invalid_dangling_and_nested_out_paths
case_zero_viewport_and_max_frames_1
case_headless_env_isolation_and_smoke

print_creative_summary
