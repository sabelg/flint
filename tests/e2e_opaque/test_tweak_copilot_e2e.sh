#!/usr/bin/env bash
# Master 4-Tier Opaque-Box E2E Test Suite for Flint Engine v5 (`tweak-panel` Audit Remediation)
# Covers F1-F13 across Tiers 1-4 (70 Tier 1, 73 Tier 2, 15 Tier 3, 7 Tier 4 = 165 test cases).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SUITE_DIR="${SCRIPT_DIR}/tweak_copilot"
export ROOT

# shellcheck source=tweak_copilot/common.sh
source "${SUITE_DIR}/common.sh"
# shellcheck source=tweak_copilot/cli_hygiene.sh
source "${SUITE_DIR}/cli_hygiene.sh"

TIER="all"
BASELINE_ONLY=0
DRY_RUN=0
OPT="${FLINT_OPAQUE_OPT:--O3}"
JOBS="${FLINT_OPAQUE_JOBS:-1}"
FILTER=""
KEEP_TMP=0
TIMEOUT_MOJO="${FLINT_E2E_TIMEOUT:-180}"
TIMEOUT_STUDIO="${FLINT_E2E_STUDIO_TIMEOUT:-300}"

usage() {
    cat <<'EOF'
Usage: tests/e2e_opaque/test_tweak_copilot_e2e.sh [options]
  --tier <1|2|3|4|all>   Select test tier (default: all)
  --baseline-only        Run only pre-M1/M2/M3 baseline checks + baseline Mojo harness
  --dry-run              Check shell syntax, Mojo toolchain, harness files, and print manifest
  --opt <-O0|-O1|-O2|-O3>
                         Optimization level for .mojo harnesses (default: -O3, env: FLINT_OPAQUE_OPT)
  --jobs|-j <N>          Parallel .mojo harness builds (default: 1, env: FLINT_OPAQUE_JOBS)
  --filter <substr>      Run subset whose test case ID matches <substr>
  --keep-tmp             Preserve temporary directory on exit
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            [[ $# -ge 2 ]] || { echo "Error: --tier requires a value" >&2; exit 2; }
            TIER="$2"
            shift 2
            ;;
        --tier=*)
            TIER="${1#--tier=}"
            shift
            ;;
        --baseline-only)
            BASELINE_ONLY=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --opt)
            [[ $# -ge 2 ]] || { echo "Error: --opt requires a value" >&2; exit 2; }
            OPT="$2"
            shift 2
            ;;
        --opt=*)
            OPT="${1#--opt=}"
            shift
            ;;
        --jobs|-j)
            [[ $# -ge 2 ]] || { echo "Error: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#--jobs=}"
            shift
            ;;
        --filter)
            [[ $# -ge 2 ]] || { echo "Error: --filter requires a value" >&2; exit 2; }
            FILTER="$2"
            shift 2
            ;;
        --filter=*)
            FILTER="${1#--filter=}"
            shift
            ;;
        --keep-tmp)
            KEEP_TMP=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$TIER" in
    1|2|3|4|all) ;;
    *) echo "Error: Invalid --tier '$TIER' (expected 1|2|3|4|all)" >&2; exit 2 ;;
esac
case "$OPT" in
    -O0|-O1|-O2|-O3) ;;
    *) echo "Error: Invalid --opt '$OPT' (expected -O0|-O1|-O2|-O3)" >&2; exit 2 ;;
esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: Invalid --jobs '$JOBS'" >&2; exit 2; }

export TIER BASELINE_ONLY OPT FILTER

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] Checking shell syntax..."
    bash -n "${BASH_SOURCE[0]}" "${SUITE_DIR}/common.sh" "${SUITE_DIR}/cli_hygiene.sh" || exit 1
    echo "[DRY-RUN] Checking Mojo toolchain..."
    resolve_mojo_env || exit 1
    echo "[DRY-RUN] Mojo: $("$MOJO_BIN" --version 2>/dev/null | head -n 1)"
    echo "[DRY-RUN] Checking harness files..."
    for f in \
        "${SUITE_DIR}/common.sh" \
        "${SUITE_DIR}/cli_hygiene.sh" \
        "${SUITE_DIR}/harness_baseline.mojo" \
        "${SUITE_DIR}/harness_tweak_panel_gpu.mojo" \
        "${SUITE_DIR}/harness_copilot_runtime.mojo" \
        "${SUITE_DIR}/harness_studio_pie_copilot.mojo"; do
        [[ -f "$f" ]] || { echo "[DRY-RUN] MISSING: $f" >&2; exit 1; }
        echo "  OK  ${f#${ROOT}/}"
    done
    cat <<EOF
[DRY-RUN] Execution Manifest (4 Tiers, F1-F13):
  - cli_hygiene.sh               : F2 (CLI), F11, F12, F13, F14 -> 20 T1, 20 T2, 4 T3, 1 T4 (45 cases)
  - harness_tweak_panel_gpu.mojo : F1 (UiDrawList, Resource)    ->  6 T1,  8 T2, 0 T3, 1 T4 (15 cases)
  - harness_copilot_runtime.mojo : F4, F5, F10 (non-Studio)     ->  8 T1, 15 T2, 1 T3, 0 T4 (24 cases)
  - harness_studio_pie_copilot.mojo : F3, F4-F10 (FlintStudioState) -> 36 T1, 30 T2, 10 T3, 5 T4 (81 cases)
  - harness_baseline.mojo        : Pre-M1/M2/M3 baseline sanity (--baseline-only)
  Total full-suite planned cases: 70 Tier 1 + 73 Tier 2 + 15 Tier 3 + 7 Tier 4 = 165 cases
EOF
    exit 0
fi

resolve_mojo_env || exit 1
ensure_build_stamp

TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
TMP_BASE="${TMP_BASE:-/}"
TMPD="$(mktemp -d "${TMP_BASE%/}/flint_tweak_copilot_e2e_XXXXXX")"
export TMPD
mkdir -p "${TMPD}/bin" "${TMPD}/logs" "${TMPD}/xdg_state"

cleanup_tmp() {
    local rc=$?
    if [[ "$KEEP_TMP" -eq 0 && -n "${TMPD:-}" && "$TMPD" != "/" && "$TMPD" == "${TMP_BASE%/}/flint_tweak_copilot_e2e_"* ]]; then
        rm -rf "$TMPD"
    elif [[ "$KEEP_TMP" -eq 1 ]]; then
        echo "[INFO] Preserved TMPD=${TMPD}"
    fi
    return "$rc"
}
trap cleanup_tmp EXIT

echo "================================================================"
echo " Flint TweakPanel & Copilot 4-Tier E2E Suite"
echo " TIER=${TIER} OPT=${OPT} JOBS=${JOBS} BASELINE_ONLY=${BASELINE_ONLY} FILTER=${FILTER:-<none>}"
echo "================================================================"

harness_matches_filter() {
    local stem="$1"
    local src="$2"
    local flt="$3"
    local tier="$4"
    [[ -z "$flt" ]] && return 0
    [[ "$stem" == *"$flt"* ]] && return 0
    local cid
    while IFS= read -r cid; do
        if [[ "$tier" != "all" && "$cid" != "t${tier}_"* ]]; then
            continue
        fi
        if [[ "$cid" == *"$flt"* ]]; then
            return 0
        fi
    done < <(grep -oE '_should_run\("[^"]+"' "$src" | sed 's/^_should_run("//; s/"$//')
    return 1
}

if [[ "$BASELINE_ONLY" -eq 1 ]]; then
    # 1. Run baseline-safe CLI/Hygiene checks & emit explicit skips for M1/M3 checks
    run_cli_hygiene_tier "$TIER"

    # 2. Emit explicit skips for M1/M2 Mojo harnesses that match TIER and FILTER
    if [[ "$TIER" == "1" || "$TIER" == "2" || "$TIER" == "4" || "$TIER" == "all" ]] \
        && harness_matches_filter "harness_tweak_panel_gpu" "${SUITE_DIR}/harness_tweak_panel_gpu.mojo" "$FILTER" "$TIER"; then
        skip_baseline_test "harness_tweak_panel_gpu (15 cases: F1 + Tier 4)" "M1"
    fi
    if [[ "$TIER" == "1" || "$TIER" == "2" || "$TIER" == "3" || "$TIER" == "all" ]] \
        && harness_matches_filter "harness_copilot_runtime" "${SUITE_DIR}/harness_copilot_runtime.mojo" "$FILTER" "$TIER"; then
        skip_baseline_test "harness_copilot_runtime (24 cases: F4, F5, F10)" "M2"
    fi
    if harness_matches_filter "harness_studio_pie_copilot" "${SUITE_DIR}/harness_studio_pie_copilot.mojo" "$FILTER" "$TIER"; then
        skip_baseline_test "harness_studio_pie_copilot (81 cases: F3, F4-F10)" "M1+M2"
    fi

    # 3. Compile and run pre-M1/M2/M3 baseline Mojo harness at $OPT --Werror (Tier 1 / all only)
    if [[ ( "$TIER" == "1" || "$TIER" == "all" ) && ( -z "$FILTER" || "$FILTER" != t[1-4]_* ) ]]; then
        base_src="${SUITE_DIR}/harness_baseline.mojo"
        if harness_matches_filter "harness_baseline" "$base_src" "$FILTER" "all"; then
            base_bin="${TMPD}/bin/harness_baseline"
            base_log="${TMPD}/logs/harness_baseline.compile.log"
            echo "[BUILD] harness_baseline.mojo (${OPT} --Werror)..."
            if compile_mojo_harness "$base_src" "$base_bin" "$OPT" "$base_log"; then
                run_harness_and_aggregate "$base_bin" "$TIER" "$FILTER" "$TIMEOUT_MOJO" "${TMPD}/ws_baseline"
            else
                fail_test "compile_harness_baseline" "$(tail -n 10 "$base_log" | tr '\n' ' ')"
            fi
        fi
    fi
else
    # Full 4-tier mode (M1/M2/M3)
    declare -a CANDIDATE_STEMS=()
    if [[ "$TIER" == "1" || "$TIER" == "2" || "$TIER" == "4" || "$TIER" == "all" ]]; then
        CANDIDATE_STEMS+=("harness_tweak_panel_gpu")
    fi
    if [[ "$TIER" == "1" || "$TIER" == "2" || "$TIER" == "3" || "$TIER" == "all" ]]; then
        CANDIDATE_STEMS+=("harness_copilot_runtime")
    fi
    CANDIDATE_STEMS+=("harness_studio_pie_copilot")

    declare -a HARNESS_STEMS=()
    for stem in "${CANDIDATE_STEMS[@]}"; do
        if harness_matches_filter "$stem" "${SUITE_DIR}/${stem}.mojo" "$FILTER" "$TIER"; then
            HARNESS_STEMS+=("$stem")
        fi
    done

    # Parallel compile selected .mojo harnesses
    declare -a BUILD_PIDS=()
    declare -a BUILD_STEMS=()
    active_jobs=0
    for stem in "${HARNESS_STEMS[@]}"; do
        src="${SUITE_DIR}/${stem}.mojo"
        out_bin="${TMPD}/bin/${stem}"
        log_f="${TMPD}/logs/${stem}.compile.log"
        echo "[BUILD] ${stem}.mojo (${OPT} --Werror)..."
        compile_mojo_harness "$src" "$out_bin" "$OPT" "$log_f" &
        BUILD_PIDS+=($!)
        BUILD_STEMS+=("$stem")
        active_jobs=$((active_jobs + 1))
        if [[ "$active_jobs" -ge "$JOBS" ]]; then
            wait "${BUILD_PIDS[0]}" || true
            BUILD_PIDS=("${BUILD_PIDS[@]:1}")
            active_jobs=$((active_jobs - 1))
        fi
    done
    wait || true

    # Execute compiled Mojo harnesses
    for stem in "${BUILD_STEMS[@]}"; do
        out_bin="${TMPD}/bin/${stem}"
        log_f="${TMPD}/logs/${stem}.compile.log"
        tmo="$TIMEOUT_MOJO"
        if [[ "$stem" == "harness_studio_pie_copilot" ]]; then
            tmo="$TIMEOUT_STUDIO"
        fi
        if [[ -x "$out_bin" ]]; then
            run_harness_and_aggregate "$out_bin" "$TIER" "$FILTER" "$tmo" "${TMPD}/ws_${stem}"
        else
            fail_test "compile_${stem}" "$(tail -n 12 "$log_f" | tr '\n' ' ')"
        fi
    done

    # Execute CLI & Repo Hygiene checks
    run_cli_hygiene_tier "$TIER"
fi

echo "----------------------------------------------------------------"
echo "[SUMMARY] ${PASS}/${TOTAL} passed (fail=${FAIL}, skip=${SKIP})"
if [[ "$FAIL" -eq 0 && ( "$PASS" -gt 0 || ( "$BASELINE_ONLY" -eq 1 && "$SKIP" -gt 0 ) ) ]]; then
    exit 0
fi
exit 1
