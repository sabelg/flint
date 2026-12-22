#!/usr/bin/env bash
# PHASES: m1
# Tier 1 Feature Coverage: Area A1 — Stage3D CLI --shots, --out, --headless-smoke & Visual Output Verification (F2, F4, F5, F6, F7)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t1_m1_shots"

if ! resolve_mojo_env; then
    record_case_fail "m1_cli_compile_hello_stage_and_probe" "resolve_mojo_env failed"
    print_creative_summary
fi

mkdir -p "${TMPD}/bin" "${TMPD}/wd_default" "${TMPD}/custom" "${TMPD}/moods" "${TMPD}/lights" "${TMPD}/water"

SKETCH_01_BIN="${TMPD}/bin/sketch_01"
CLI_PROBE_SRC="${TMPD}/cli_probe.mojo"
CLI_PROBE_BIN="${TMPD}/bin/cli_probe"
COMPILE_READY=0

cat >"${CLI_PROBE_SRC}" <<'MOJO'
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import env_value
from flint.sketch import Stage3D, StageMaterial


def _box(hx: Float32, hy: Float32, hz: Float32) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=0.04)
    return mb^.finish()


def _sphere(r: Float32) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=16, segments=24)
    return mb^.finish()


def main():
    var mood_name = env_value("PROBE_MOOD")
    if mood_name.byte_length() == 0:
        mood_name = "golden_hour"
    var light_mode = env_value("PROBE_LIGHTS")
    var water_mode = env_value("PROBE_WATER")

    var stage = Stage3D("CLI Probe", width=480, height=270, mood=mood_name, headless=True)
    var floor_mat = StageMaterial.pbr(Vec3(0.45, 0.42, 0.38), roughness=0.72, metallic=0.05)
    var metal_mat = StageMaterial.pbr(Vec3(0.86, 0.68, 0.36), roughness=0.24, metallic=0.85)
    var accent_mat = StageMaterial.pbr(Vec3(0.22, 0.52, 0.85), roughness=0.38, metallic=0.15)
    var glass_mat = StageMaterial.glass(Vec3(0.75, 0.94, 1.0), roughness=0.04, ior=1.5, opacity=0.12)

    _ = stage.add(_box(4.5, 0.2, 4.5), floor_mat, pos=Vec3(0.0, -0.5, 0.0))
    _ = stage.add(_box(0.75, 1.1, 0.75), metal_mat, pos=Vec3(-1.1, 0.8, 0.0))
    _ = stage.add(_sphere(0.85), accent_mat, pos=Vec3(1.1, 0.85, 0.2))
    _ = stage.add(_sphere(0.55), glass_mat, pos=Vec3(0.0, 1.35, 1.2))

    if light_mode == "warm_dramatic":
        stage.sun(25.0, 12.0, Vec3(1.0, 0.65, 0.30), 4.5)
        _ = stage.point_light(Vec3(0.0, 1.8, 1.4), Vec3(1.0, 0.45, 0.15), intensity=28.0, radius=12.0)
        _ = stage.spot_light(Vec3(-3.0, 3.5, 2.5), Vec3(0.0, 0.5, 0.0), Vec3(1.0, 0.85, 0.45), intensity=32.0, radius=16.0)
    elif light_mode == "cool_flat":
        stage.sun(180.0, 75.0, Vec3(0.55, 0.75, 1.0), 1.4)

    if water_mode == "on":
        stage.water_plane(
            y=0.05,
            absorption=Vec3(0.30, 0.09, 0.04),
            wave_scale=0.85,
            foam=0.35,
            bounds_min_xz=(Float32(-10.0), Float32(-10.0)),
            bounds_max_xz=(Float32(10.0), Float32(10.0)),
        )
        _ = stage.particles("sparks", pos=Vec3(0.0, 1.5, 0.5), rate=40.0, scale=1.5)

    stage.frame_all(padding=1.12)
    stage.run()
MOJO

test_case_compile_hello_and_probe() {
    local opt="${E2E_MOJO_OPT:--O3}"
    local log1="${TMPD}/compile_hello.log"
    local log2="${TMPD}/compile_probe.log"
    local rc1=0 rc2=0

    "$MOJO_BIN" build -I "${ROOT}/src" "$opt" --fp-mode contract=off --Werror \
        "${ROOT}/examples/sketches/01_hello_stage.mojo" -o "$SKETCH_01_BIN" >"$log1" 2>&1 || rc1=$?
    if [[ "$rc1" -ne 0 || ! -x "$SKETCH_01_BIN" ]]; then
        record_case_fail "m1_cli_compile_hello_stage_and_probe" "01_hello_stage.mojo failed --Werror build (rc=${rc1}): $(tail -n 10 "$log1" | tr '\n' ' ')"
        return
    fi

    "$MOJO_BIN" build -I "${ROOT}/src" "$opt" --fp-mode contract=off --Werror \
        "$CLI_PROBE_SRC" -o "$CLI_PROBE_BIN" >"$log2" 2>&1 || rc2=$?
    if [[ "$rc2" -ne 0 || ! -x "$CLI_PROBE_BIN" ]]; then
        record_case_fail "m1_cli_compile_hello_stage_and_probe" "cli_probe.mojo failed --Werror build (rc=${rc2}): $(tail -n 10 "$log2" | tr '\n' ' ')"
        return
    fi

    COMPILE_READY=1
    record_case_pass "m1_cli_compile_hello_stage_and_probe"
}

test_case_shots_default_path() {
    if [[ "$COMPILE_READY" -ne 1 ]]; then
        record_case_fail "m1_cli_shots_default_path" "binaries did not compile"
        return
    fi
    local rc=0
    local run_log="${TMPD}/wd_default/run.log"
    (
        cd "${TMPD}/wd_default"
        timeout -k 5 120 "$SKETCH_01_BIN" --shots >"$run_log" 2>&1
    ) || rc=$?
    local default_png="${TMPD}/wd_default/build/shots/flint_sketch.png"
    if [[ "$rc" -ne 0 || ! -f "$default_png" ]]; then
        record_case_fail "m1_cli_shots_default_path" "--shots failed (rc=${rc}, exists=$( [[ -f "$default_png" ]] && echo yes || echo no ))"
        return
    fi
    if ! validate_png_non_blank "$default_png" 1280 720 64 --ignore-alpha --min-variance 10.0 >/dev/null 2>&1; then
        record_case_fail "m1_cli_shots_default_path" "default shot failed validate_png_non_blank: $default_png"
        return
    fi
    record_case_pass "m1_cli_shots_default_path"
}

test_case_shots_custom_out_and_smoke() {
    if [[ "$COMPILE_READY" -ne 1 ]]; then
        record_case_fail "m1_cli_shots_custom_out_and_smoke" "binaries did not compile"
        return
    fi
    local shot_out="${TMPD}/custom/shot.png"
    local smoke_out="${TMPD}/custom/smoke.png"
    local env_out="${TMPD}/custom/env_headless.png"
    local rc=0

    (cd "${TMPD}/custom" && timeout -k 5 120 "$SKETCH_01_BIN" --shots --out "$shot_out" >"${TMPD}/custom/shot.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$shot_out" 1280 720 64 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_shots_custom_out_and_smoke" "--shots --out failed (rc=${rc})"
        return
    fi

    rc=0
    (cd "${TMPD}/custom" && timeout -k 5 120 "$SKETCH_01_BIN" --headless-smoke --out "$smoke_out" >"${TMPD}/custom/smoke.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$smoke_out" 1280 720 64 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_shots_custom_out_and_smoke" "--headless-smoke --out failed (rc=${rc})"
        return
    fi

    rc=0
    (cd "${TMPD}/custom" && FLINT_HEADLESS=1 timeout -k 5 120 "$SKETCH_01_BIN" --shots --out "$env_out" >"${TMPD}/custom/env.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$env_out" 1280 720 64 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_shots_custom_out_and_smoke" "FLINT_HEADLESS=1 --shots --out failed (rc=${rc})"
        return
    fi

    record_case_pass "m1_cli_shots_custom_out_and_smoke"
}

test_case_mood_presets_render_distinct() {
    if [[ "$COMPILE_READY" -ne 1 ]]; then
        record_case_fail "m1_cli_mood_presets_render_distinct" "binaries did not compile"
        return
    fi
    local moods=("golden_hour" "overcast_studio" "neon_rain" "moonlit_fog" "stylized_meadow" "void_gallery")
    local m png rc=0
    for m in "${moods[@]}"; do
        png="${TMPD}/moods/${m}.png"
        rc=0
        (cd "${TMPD}/moods" && PROBE_MOOD="$m" timeout -k 5 120 "$CLI_PROBE_BIN" --shots --out "$png" >"${TMPD}/moods/${m}.log" 2>&1) || rc=$?
        if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$png" 480 270 16 --ignore-alpha >/dev/null 2>&1; then
            record_case_fail "m1_cli_mood_presets_render_distinct" "mood ${m} failed render/non-blank check (rc=${rc})"
            return
        fi
    done

    local -a pairs=(
        "golden_hour:neon_rain"
        "golden_hour:void_gallery"
        "stylized_meadow:moonlit_fog"
        "overcast_studio:neon_rain"
    )
    local p a b
    for p in "${pairs[@]}"; do
        a="${p%%:*}"
        b="${p##*:}"
        if ! validate_png_diff "${TMPD}/moods/${a}.png" "${TMPD}/moods/${b}.png" 0.05 --ignore-alpha >/dev/null 2>&1; then
            record_case_fail "m1_cli_mood_presets_render_distinct" "moods ${a} and ${b} rendered too similarly"
            return
        fi
    done

    record_case_pass "m1_cli_mood_presets_render_distinct"
}

test_case_lights_sun_affect_output() {
    if [[ "$COMPILE_READY" -ne 1 ]]; then
        record_case_fail "m1_cli_lights_sun_affect_output" "binaries did not compile"
        return
    fi
    local warm_png="${TMPD}/lights/warm.png"
    local cool_png="${TMPD}/lights/cool.png"
    local rc=0

    (cd "${TMPD}/lights" && PROBE_LIGHTS="warm_dramatic" timeout -k 5 120 "$CLI_PROBE_BIN" --shots --out "$warm_png" >"${TMPD}/lights/warm.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$warm_png" 480 270 16 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_lights_sun_affect_output" "warm_dramatic render failed (rc=${rc})"
        return
    fi

    rc=0
    (cd "${TMPD}/lights" && PROBE_LIGHTS="cool_flat" timeout -k 5 120 "$CLI_PROBE_BIN" --shots --out "$cool_png" >"${TMPD}/lights/cool.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$cool_png" 480 270 16 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_lights_sun_affect_output" "cool_flat render failed (rc=${rc})"
        return
    fi

    if ! validate_png_diff "$warm_png" "$cool_png" 0.02 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_lights_sun_affect_output" "lighting/sun change did not visibly affect PNG output"
        return
    fi

    record_case_pass "m1_cli_lights_sun_affect_output"
}

test_case_water_plane_and_particles_render() {
    if [[ "$COMPILE_READY" -ne 1 ]]; then
        record_case_fail "m1_cli_water_plane_and_particles_render" "binaries did not compile"
        return
    fi
    local off_png="${TMPD}/water/off.png"
    local on_png="${TMPD}/water/on.png"
    local rc=0

    (cd "${TMPD}/water" && PROBE_WATER="off" timeout -k 5 120 "$CLI_PROBE_BIN" --shots --out "$off_png" >"${TMPD}/water/off.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$off_png" 480 270 16 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_water_plane_and_particles_render" "water/particles off render failed (rc=${rc})"
        return
    fi

    rc=0
    (cd "${TMPD}/water" && PROBE_WATER="on" timeout -k 5 120 "$CLI_PROBE_BIN" --shots --out "$on_png" >"${TMPD}/water/on.log" 2>&1) || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$on_png" 480 270 16 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_water_plane_and_particles_render" "water/particles on render failed (rc=${rc})"
        return
    fi

    if ! validate_png_diff "$off_png" "$on_png" 0.01 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m1_cli_water_plane_and_particles_render" "water_plane + particles did not visibly affect PNG output"
        return
    fi

    record_case_pass "m1_cli_water_plane_and_particles_render"
}

test_case_compile_hello_and_probe
test_case_shots_default_path
test_case_shots_custom_out_and_smoke
test_case_mood_presets_render_distinct
test_case_lights_sun_affect_output
test_case_water_plane_and_particles_render

print_creative_summary
