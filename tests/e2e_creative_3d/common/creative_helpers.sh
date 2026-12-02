#!/usr/bin/env bash
# Shared shell helpers for /home/user/flint/tests/e2e_creative_3d/

CREATIVE_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CREATIVE_COMMON_DIR

if [[ -z "${ROOT:-}" ]]; then
    ROOT="$(cd "${CREATIVE_COMMON_DIR}/../../.." && pwd)"
fi
export ROOT
export FLINT_ROOT="${FLINT_ROOT:-$ROOT}"
export PYTHONDONTWRITEBYTECODE=1
export MCP_CLIENT_DIR="${ROOT}/tests/e2e_studio/common"

# Bridge FLINT_CREATIVE_E2E_* <-> FLINT_STUDIO_E2E_* so e2e_helpers.sh
# (resolve_bin, make_isolated_tmp) shares the creative_3d tmp/bin cache and --keep-tmp.
if [[ -n "${FLINT_CREATIVE_E2E_TMP:-}" && -z "${FLINT_STUDIO_E2E_TMP:-}" ]]; then
    export FLINT_STUDIO_E2E_TMP="$FLINT_CREATIVE_E2E_TMP"
elif [[ -n "${FLINT_STUDIO_E2E_TMP:-}" && -z "${FLINT_CREATIVE_E2E_TMP:-}" ]]; then
    export FLINT_CREATIVE_E2E_TMP="$FLINT_STUDIO_E2E_TMP"
fi

if [[ -n "${FLINT_CREATIVE_E2E_KEEP_TMP:-}" && -z "${FLINT_STUDIO_E2E_KEEP_TMP:-}" ]]; then
    export FLINT_STUDIO_E2E_KEEP_TMP="$FLINT_CREATIVE_E2E_KEEP_TMP"
elif [[ -n "${FLINT_STUDIO_E2E_KEEP_TMP:-}" && -z "${FLINT_CREATIVE_E2E_KEEP_TMP:-}" ]]; then
    export FLINT_CREATIVE_E2E_KEEP_TMP="$FLINT_STUDIO_E2E_KEEP_TMP"
fi

# shellcheck source=../../e2e_studio/common/e2e_helpers.sh
source "${ROOT}/tests/e2e_studio/common/e2e_helpers.sh"

SKETCH_HOST_BIN=""

resolve_sketch_host_bin() {
    SKETCH_HOST_BIN=""
    resolve_bin "flint-sketch-host" "sketch_host" || return 1
    SKETCH_HOST_BIN="$RESOLVED_BIN"
    export SKETCH_HOST_BIN
    return 0
}

validate_png_non_blank() {
    local png="$1"
    local min_w="${2:-1}"
    local min_h="${3:-1}"
    local min_colors="${4:-2}"
    local -a extra=()
    if [[ $# -ge 5 ]]; then
        extra=("${@:5}")
    fi
    python3 -B "${CREATIVE_COMMON_DIR}/png_inspect.py" \
        check-nonblank "$png" "$min_w" "$min_h" "$min_colors" "${extra[@]}"
}

validate_png_diff() {
    local png_a="$1"
    local png_b="$2"
    local min_diff_frac="${3:-0.01}"
    local -a extra=()
    if [[ $# -ge 4 ]]; then
        extra=("${@:4}")
    fi
    python3 -B "${CREATIVE_COMMON_DIR}/png_inspect.py" \
        check-diff "$png_a" "$png_b" "$min_diff_frac" "${extra[@]}"
}

record_case_pass() {
    local name="$1"
    PASS=$((PASS + 1))
    TOTAL=$((TOTAL + 1))
    echo "[CASE_PASS] ${name}"
}

record_case_fail() {
    local name="$1"
    local reason="${2:-}"
    FAIL=$((FAIL + 1))
    TOTAL=$((TOTAL + 1))
    if [[ -n "$reason" ]]; then
        echo "[CASE_FAIL] ${name}: ${reason}"
    else
        echo "[CASE_FAIL] ${name}"
    fi
}

print_creative_summary() {
    echo "[SUMMARY] ${PASS}/${TOTAL} passed (${FAIL} failed)"
    if [[ "$TOTAL" -gt 0 && "$FAIL" -eq 0 ]]; then
        exit 0
    fi
    exit 1
}
