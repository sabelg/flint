#!/usr/bin/env bash
# Master orchestrator for the R1-R7 4-Tier Opaque-Box E2E Suite.
set -uo pipefail

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SUITE_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=common.sh
source "${SUITE_DIR}/common.sh"

TIER="all"
FLINT_E2E_OPT="${FLINT_E2E_OPT:--O3}"
R1_R7_DRY_RUN=0
R1_R7_LIST=0
R1_R7_FILTER=""

usage() {
    cat <<'EOF'
Usage: tests/e2e_opaque/r1_r7_suite/run_r1_r7.sh [options]
  --tier <1|2|3|4|all>   Select tier to execute (default: all)
  --dry-run              List planned test cases without compiling/executing
  --list                 List matching test case IDs and descriptions
  --filter <regex>       Run only cases whose ID matches <regex>
  --opt <-O0|-O1|-O2|-O3>
                         Mojo compiler optimization level (default: -O3)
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
        --dry-run)
            R1_R7_DRY_RUN=1
            shift
            ;;
        --list)
            R1_R7_LIST=1
            R1_R7_DRY_RUN=1
            shift
            ;;
        --filter)
            [[ $# -ge 2 ]] || { echo "Error: --filter requires a value" >&2; exit 2; }
            R1_R7_FILTER="$2"
            shift 2
            ;;
        --filter=*)
            R1_R7_FILTER="${1#--filter=}"
            shift
            ;;
        --opt)
            [[ $# -ge 2 ]] || { echo "Error: --opt requires a value" >&2; exit 2; }
            FLINT_E2E_OPT="$2"
            shift 2
            ;;
        --opt=*)
            FLINT_E2E_OPT="${1#--opt=}"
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
case "$FLINT_E2E_OPT" in
    -O0|-O1|-O2|-O3) ;;
    *) echo "Error: Invalid --opt '$FLINT_E2E_OPT' (expected -O0|-O1|-O2|-O3)" >&2; exit 2 ;;
esac

export FLINT_E2E_OPT R1_R7_DRY_RUN R1_R7_LIST R1_R7_FILTER

if [[ "$R1_R7_DRY_RUN" -eq 0 && "$R1_R7_LIST" -eq 0 ]]; then
    r1_r7_resolve_mojo || exit 1
fi

run_single_tier() {
    local t="$1"
    case "$t" in
        1|2)
            local mod_info
            for mod_info in \
                "tier_r1_b3dm.sh:run_tier_r1_tests" \
                "tier_r2_render.sh:run_tier_r2_tests" \
                "tier_r3_streaming.sh:run_tier_r3_tests" \
                "tier_r4_web.sh:run_tier_r4_tests" \
                "tier_r5_video.sh:run_tier_r5_tests" \
                "tier_r6_3dgs_studio.sh:run_tier_r6_tests" \
                "tier_r7_compliance.sh:run_tier_r7_tests"; do
                local script_name="${mod_info%%:*}"
                local fn_name="${mod_info##*:}"
                local script_path="${SUITE_DIR}/${script_name}"
                if [[ -f "$script_path" ]]; then
                    # shellcheck disable=SC1090
                    source "$script_path"
                    if declare -F "$fn_name" >/dev/null 2>&1; then
                        local mod_rc=0
                        "$fn_name" "$t" || mod_rc=$?
                        if [[ "$mod_rc" -ne 0 ]]; then
                            r1_r7_record_fail "$script_name" "${fn_name} tier=${t} exited ${mod_rc}"
                        fi
                    fi
                fi
            done
            ;;
        3)
            if [[ -f "${SUITE_DIR}/tier_t3_cross_feature.sh" ]]; then
                # shellcheck source=tier_t3_cross_feature.sh
                source "${SUITE_DIR}/tier_t3_cross_feature.sh"
                if declare -F run_tier3_tests >/dev/null 2>&1; then
                    local mod_rc=0
                    run_tier3_tests || mod_rc=$?
                    if [[ "$mod_rc" -ne 0 ]]; then
                        r1_r7_record_fail "tier_t3_cross_feature.sh" "run_tier3_tests exited ${mod_rc}"
                    fi
                fi
            fi
            ;;
        4)
            if [[ -f "${SUITE_DIR}/tier_t4_workflows.sh" ]]; then
                # shellcheck source=tier_t4_workflows.sh
                source "${SUITE_DIR}/tier_t4_workflows.sh"
                if declare -F run_tier4_tests >/dev/null 2>&1; then
                    local mod_rc=0
                    run_tier4_tests || mod_rc=$?
                    if [[ "$mod_rc" -ne 0 ]]; then
                        r1_r7_record_fail "tier_t4_workflows.sh" "run_tier4_tests exited ${mod_rc}"
                    fi
                fi
            fi
            ;;
    esac
}

echo "================================================================"
echo " Flint Engine v5 R1-R7 E2E Suite (tier=${TIER}, opt=${FLINT_E2E_OPT})"
echo "================================================================"

if [[ "$TIER" == "all" ]]; then
    for t in 1 2 3 4; do
        run_single_tier "$t"
    done
else
    run_single_tier "$TIER"
fi

r1_r7_summary
