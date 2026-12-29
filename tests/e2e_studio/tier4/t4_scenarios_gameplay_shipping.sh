#!/usr/bin/env bash
# AREA: r1 m0 m2 m3
# Tier 4 Real-World Application Scenarios (Scenarios 3 & 5):
#   S3: Behaviour loop — gameplay-so + HotReloadHost (FlintPluginApiV2/PodComponentSchema)
#       + KCC + Trigger (OnEnter/OnExit, entity_from_body) + BehaviorTreeComponent
#       + NavPlugin/NavMesh + AudioPlugin/AudioServer + game_hud() + Shift+F1 camera possession
#   S5: Full shipping acceptance — examples/test_harness_game/ (and flint.sh new) -> package
#       -> relocated clean-dir run.sh (headless golden-image FLIP + input-replay) under run_in_clean_env

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/e2e_helpers.sh
source "${SCRIPT_DIR}/../common/e2e_helpers.sh"

make_isolated_tmp "flint_t4_gameplay_ship"
resolve_mojo_env || {
    fail_test "t4_gameplay_ship_toolchain" "resolve_mojo_env failed"
    print_summary_and_exit
}
resolve_studio_probes "$@" || exit 1


# ---------------------------------------------------------------------------
# Scenario 3: Behaviour Loop — gameplay-so + HotReloadHost (FlintPluginApiV2)
#   + KCC + Trigger (OnEnter/OnExit, entity_from_body) + BehaviorTreeComponent
#   + NavPlugin/NavMesh + AudioPlugin/AudioServer + game_hud() + Shift+F1 PIE camera
# ---------------------------------------------------------------------------
test_t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1() {
    local proj="${TMPD}/s3_gameplay_proj"
    if ! bash "${ROOT}/tools/flint.sh" new "$proj" >/dev/null 2>&1; then
        fail_test "t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1" "flint.sh new failed"
        return
    fi

    # 1. Verify tools/flint.sh gameplay-so builds a project gameplay .so
    if ! grep -q "gameplay-so" "${ROOT}/tools/flint.sh"; then
        fail_test "t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1" "M2 F22 contract pending: tools/flint.sh missing 'gameplay-so' subcommand"
        return
    fi

    local gp_src="${proj}/src/gameplay.mojo"
    cat >"$gp_src" <<'MOJO'
from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2, PodComponentSchema

@export("flint_plugin_api_version")
def flint_plugin_api_version() abi("C") -> UInt32:
    return FLINT_PLUGIN_API_VERSION

@export("flint_plugin_on_load")
def flint_plugin_on_load(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> Int32:
    return 0

@export("flint_plugin_on_step")
def flint_plugin_on_step(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _dt: Float32) abi("C") -> Int32:
    return 1

@export("flint_plugin_on_unload")
def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:
    pass
MOJO

    local so_out so_rc=0
    so_out="$(cd "$proj" && bash "${ROOT}/tools/flint.sh" gameplay-so 2>&1)" || so_rc=$?
    if [[ "$so_rc" -ne 0 ]]; then
        fail_test "t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1" "flint.sh gameplay-so failed (rc=$so_rc): $so_out"
        return
    fi

    local so_file
    so_file="$(find "${proj}/build" -maxdepth 3 -type f -name '*.so' -size +0c -print -quit 2>/dev/null || true)"
    if [[ -z "$so_file" || ! -f "$so_file" ]]; then
        fail_test "t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1" "flint.sh gameplay-so did not produce a non-empty .so in ${proj}/build"
        return
    fi

    # 2. Compile & execute headless Mojo PIE behaviour loop exercising all Scenario 3 subsystems
    local probe_bin="${STUDIO_PROBE_DIR}/s3_behaviour_probe"

    local probe_out probe_rc=0
    probe_out="$("$probe_bin" "$proj" "${ROOT}/tools/flint.sh" "$so_file" "${TMPD}/s3_sfx.wav" 2>&1)" || probe_rc=$?
    if [[ "$probe_rc" -ne 0 ]]; then
        fail_test "t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1" "s3_probe failed (rc=$probe_rc): $probe_out"
        return
    fi

    pass_test "t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1"
}

# ---------------------------------------------------------------------------
# Scenario 5a: flint.sh new -> assets/main.flscn -> flint.sh package ->
#   completely isolated clean-dir run.sh (--headless-smoke + --shots FLIP check)
# ---------------------------------------------------------------------------
test_t4_s5_scaffold_new_package_relocated_clean_run() {
    local proj="${TMPD}/s5_new_proj"
    if ! bash "${ROOT}/tools/flint.sh" new "$proj" >/dev/null 2>&1; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "flint.sh new failed"
        return
    fi

    if [[ ! -f "${proj}/assets/main.flscn" ]] || ! grep -qE 'main\.flscn|entry_scene' "${proj}/src/main.mojo"; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "M3 F26 contract pending: flint.sh new does not scaffold/load assets/main.flscn"
        return
    fi

    # Prove that the relocated player executes the shipped gameplay module.
    sed -i '/^    return Int32(1)$/i\    print("PACKAGED_GAMEPLAY_STEP")' "$proj/src/gameplay.mojo"
    local stage="${TMPD}/s5_stage"
    local pkg_out pkg_rc=0
    pkg_out="$(cd "$proj" && bash "${ROOT}/tools/flint.sh" package --out "$stage" 2>&1)" || pkg_rc=$?
    if [[ "$pkg_rc" -ne 0 ]]; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "flint.sh package failed (rc=$pkg_rc): $pkg_out"
        return
    fi

    local reloc="${TMPD}/s5_isolated_machine/game"
    mkdir -p "$(dirname "$reloc")"
    cp -a "$stage" "$reloc"
    rm -rf "$stage" "$proj"

    if grep -Fq "/home/user/flint" "${reloc}/run.sh" "${reloc}/flint.toml" || grep -Fq "${ROOT}" "${reloc}/run.sh" "${reloc}/flint.toml"; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "relocated bundle leaks repo path"
        return
    fi
    if ! validate_flpk_v3 "${reloc}/assets.flpk" "main.flscn"; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "assets.flpk missing main.flscn"
        return
    fi

    local smoke_out smoke_rc=0
    smoke_out="$(FLINT_STATE_DIR="${TMPD}/s5_state" XDG_STATE_HOME="${TMPD}/s5_xdg" run_in_clean_env "$reloc" ./run.sh --headless-smoke 2>&1)" || smoke_rc=$?
    if [[ "$smoke_rc" -ne 0 || "$(grep -c PACKAGED_GAMEPLAY_STEP <<< "$smoke_out")" != 4 ]]; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "clean-dir ./run.sh --headless-smoke failed (rc=$smoke_rc): $smoke_out"
        return
    fi

    local shot="${reloc}/s5_shot.png"
    local shots_rc=0
    FLINT_STATE_DIR="${TMPD}/s5_state" XDG_STATE_HOME="${TMPD}/s5_xdg" run_in_clean_env "$reloc" ./run.sh --shots --out "$shot" >/dev/null 2>&1 || shots_rc=$?
    if [[ "$shots_rc" -ne 0 ]] || ! validate_png_dims "$shot" 1280 720; then
        fail_test "t4_s5_scaffold_new_package_relocated_clean_run" "clean-dir ./run.sh --shots failed or invalid PNG"
        return
    fi

    pass_test "t4_s5_scaffold_new_package_relocated_clean_run"
}

# ---------------------------------------------------------------------------
# Scenario 5b: Studio-authored examples/test_harness_game/ -> flint.sh package
#   -> isolated clean directory -> run.sh headless golden-image FLIP + input-replay
# ---------------------------------------------------------------------------
test_t4_s5_test_harness_game_clean_dir_golden_and_replay() {
    local th_dir="${ROOT}/examples/test_harness_game"
    if [[ ! -d "$th_dir" || ! -f "${th_dir}/flint.toml" ]]; then
        fail_test "t4_s5_test_harness_game_clean_dir_golden_and_replay" "M3 F28 contract pending: ${th_dir} does not exist"
        return
    fi

    local th_copy="${TMPD}/th_project"
    rm -rf "$th_copy"
    mkdir -p "$th_copy"
    cp -a "${th_dir}/." "$th_copy/"
    rm -rf "${th_copy}/build" "${th_copy}/dist"

    local th_stage="${TMPD}/th_stage"
    local pkg_out pkg_rc=0
    pkg_out="$(cd "$th_copy" && bash "${ROOT}/tools/flint.sh" package --out "$th_stage" 2>&1)" || pkg_rc=$?
    if [[ "$pkg_rc" -ne 0 ]]; then
        fail_test "t4_s5_test_harness_game_clean_dir_golden_and_replay" "packaging test_harness_game failed (rc=$pkg_rc): $pkg_out"
        return
    fi

    local reloc="${TMPD}/clean_machine/test_harness_game"
    mkdir -p "$(dirname "$reloc")"
    cp -a "$th_stage" "$reloc"
    rm -rf "$th_stage"

    if grep -Fq "/home/user/flint" "${reloc}/run.sh" "${reloc}/flint.toml" || grep -Fq "${ROOT}" "${reloc}/run.sh" "${reloc}/flint.toml"; then
        fail_test "t4_s5_test_harness_game_clean_dir_golden_and_replay" "bundle run.sh or flint.toml leaks repo root"
        return
    fi
    if ! validate_flpk_v3 "${reloc}/assets.flpk"; then
        fail_test "t4_s5_test_harness_game_clean_dir_golden_and_replay" "bundle assets.flpk invalid"
        return
    fi

    local smoke_out smoke_rc=0
    smoke_out="$(FLINT_STATE_DIR="${TMPD}/th_state" XDG_STATE_HOME="${TMPD}/th_xdg" run_in_clean_env "$reloc" ./run.sh --headless-smoke 2>&1)" || smoke_rc=$?
    if [[ "$smoke_rc" -ne 0 ]]; then
        fail_test "t4_s5_test_harness_game_clean_dir_golden_and_replay" "clean-dir ./run.sh --headless-smoke failed (rc=$smoke_rc): $smoke_out"
        return
    fi

    # Verify golden-image FLIP check & input-replay check through clean-dir run.sh
    local golden_ok=0 replay_ok=0 check_out
    for gflag in "--verify-golden" "--golden-check" "--test-harness"; do
        if check_out="$(FLINT_STATE_DIR="${TMPD}/th_state" XDG_STATE_HOME="${TMPD}/th_xdg" run_in_clean_env "$reloc" ./run.sh "$gflag" 2>&1)"; then
            if grep -qiE "golden|flip" <<<"$check_out" && grep -qE '\b(PASS|OK)\b|\[PASS\]' <<<"$check_out"; then
                golden_ok=1
                break
            fi
        fi
    done
    if [[ "$golden_ok" -eq 0 ]]; then
        # Fallback: capture shot via --shots and compare against shipped golden PNG via studio_test_utils
        local shot_out="${reloc}/harness_shot.png"
        local golden_ref=""
        golden_ref="$(find "$th_dir" "$reloc" -iname '*golden*.png' -print -quit 2>/dev/null || true)"
        if [[ -n "$golden_ref" ]] && FLINT_STATE_DIR="${TMPD}/th_state" XDG_STATE_HOME="${TMPD}/th_xdg" run_in_clean_env "$reloc" ./run.sh --shots --out "$shot_out" >/dev/null 2>&1; then
            local flip_src="${TMPD}/th_flip_check.mojo"
            local flip_bin="${TMPD}/bin/th_flip_check"
            cat >"$flip_src" <<'MOJO'
from std.sys import argv
from flint.assets.image import decode_png
from flint.platform.os import read_bytes
from e2e_studio.common.studio_test_utils import verify_studio_golden

def main() raises:
    var args = argv()
    var dec = decode_png(read_bytes(String(args[1])), 16384)
    if not dec.valid:
        raise Error("invalid shot PNG")
    var res = verify_studio_golden(dec.pixels, dec.width, dec.height, String(args[2]))
    if not res[0]:
        raise Error("golden FLIP mismatch: " + res[1])
MOJO
            if "$MOJO_BIN" build -I "${ROOT}/src" -I "${ROOT}/tests" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror "$flip_src" -o "$flip_bin" >/dev/null 2>&1; then
                if "$flip_bin" "$shot_out" "$golden_ref" >/dev/null 2>&1; then
                    golden_ok=1
                fi
            fi
        fi
    fi

    for rflag in "--replay" "--input-replay" "--verify-replay" "--test-harness"; do
        if check_out="$(FLINT_STATE_DIR="${TMPD}/th_state" XDG_STATE_HOME="${TMPD}/th_xdg" run_in_clean_env "$reloc" ./run.sh "$rflag" 2>&1)"; then
            if grep -qiE "replay|sdrp" <<<"$check_out" && grep -qE '\b(PASS|OK)\b|\[PASS\]' <<<"$check_out"; then
                replay_ok=1
                break
            fi
        fi
    done

    if [[ "$golden_ok" -ne 1 || "$replay_ok" -ne 1 ]]; then
        fail_test "t4_s5_test_harness_game_clean_dir_golden_and_replay" "test_harness_game clean-dir run.sh missing golden-image (ok=$golden_ok) or input-replay (ok=$replay_ok) verification"
        return
    fi

    pass_test "t4_s5_test_harness_game_clean_dir_golden_and_replay"
}

test_t4_s3_gameplay_so_hot_reload_kcc_bt_nav_audio_hud_shift_f1
test_t4_s5_scaffold_new_package_relocated_clean_run
test_t4_s5_test_harness_game_clean_dir_golden_and_replay

print_summary_and_exit
