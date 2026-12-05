#!/usr/bin/env bash
# Master E2E Test Runner for Flint Creative 3D Pipeline (/home/user/flint/tests/e2e_creative_3d/)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export ROOT
export FLINT_ROOT="$ROOT"
export PYTHONDONTWRITEBYTECODE=1

# shellcheck source=common/creative_helpers.sh
source "${SCRIPT_DIR}/common/creative_helpers.sh"

TIER="all"
PHASE="all"
FILTER=""
LIST_ONLY=0
KEEP_TMP=0
OPT="${FLINT_CREATIVE_E2E_OPT:--O3}"
JOBS="${FLINT_CREATIVE_E2E_JOBS:-4}"

usage() {
    cat <<'EOF'
Usage: tests/e2e_creative_3d/run_all.sh [options]
  --tier <1|2|3|4|all>        Select test tier (default: all)
  --phase <m1|m2|m3|m4|m5|all>
                              Filter by Creative 3D phase (default: all)
  --filter <substr>           Substring match on test relative path
  --list                      List matching tests and exit 0
  --keep-tmp                  Preserve /tmp/flint_e2e_creative_3d_<pid> temp dir
  --opt <-O0|-O1|-O2|-O3>     Optimisation level for .mojo tests
                              (default: -O3, or $FLINT_CREATIVE_E2E_OPT)
  --jobs, -j <N>              Compile up to N .mojo tests in parallel
                              (default: 4, or $FLINT_CREATIVE_E2E_JOBS)
  -h, --help                  Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            [[ $# -ge 2 ]] || { echo "Missing value for --tier" >&2; exit 2; }
            TIER="$2"
            shift 2
            ;;
        --phase)
            [[ $# -ge 2 ]] || { echo "Missing value for --phase" >&2; exit 2; }
            PHASE="$2"
            shift 2
            ;;
        --filter)
            [[ $# -ge 2 ]] || { echo "Missing value for --filter" >&2; exit 2; }
            FILTER="$2"
            shift 2
            ;;
        --list)
            LIST_ONLY=1
            shift
            ;;
        --keep-tmp)
            KEEP_TMP=1
            shift
            ;;
        --opt)
            [[ $# -ge 2 ]] || { echo "Missing value for --opt" >&2; exit 2; }
            OPT="$2"
            shift 2
            ;;
        --jobs|-j)
            [[ $# -ge 2 ]] || { echo "Missing value for --jobs" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$OPT" in
    -O0|-O1|-O2|-O3) ;;
    *) echo "Invalid --opt: $OPT (expected -O0|-O1|-O2|-O3)" >&2; exit 2 ;;
esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid --jobs: $JOBS" >&2; exit 2; }

case "$TIER" in
    1|2|3|4|all) ;;
    *) echo "Invalid --tier: $TIER (expected 1|2|3|4|all)" >&2; exit 2 ;;
esac

case "$PHASE" in
    m1|m2|m3|m4|m5|all) ;;
    *) echo "Invalid --phase: $PHASE (expected m1|m2|m3|m4|m5|all)" >&2; exit 2 ;;
esac

matches_phase() {
    local file_path="$1"
    if [[ "$PHASE" == "all" ]]; then
        return 0
    fi
    local bname header_line has_tag=0
    bname="$(basename "$file_path")"
    if [[ "$bname" =~ _m[1-5](_|\.) ]]; then
        has_tag=1
        if [[ "$bname" == *"_${PHASE}_"* || "$bname" == *"_${PHASE}."* ]]; then
            return 0
        fi
    fi
    header_line="$(head -n 10 "$file_path" | grep -iE '^[[:space:]]*(#|//|""")[[:space:]]*PHASES:' | head -n 1 || true)"
    if [[ -n "$header_line" ]]; then
        has_tag=1
        if grep -qiE "\b(${PHASE}|all)\b" <<<"$header_line"; then
            return 0
        fi
    fi
    if [[ "$has_tag" -eq 0 ]]; then
        return 0
    fi
    return 1
}

declare -a TIERS=()
if [[ "$TIER" == "all" ]]; then
    TIERS=(1 2 3 4)
else
    TIERS=("$TIER")
fi

declare -a TESTS=()
declare -a NONEXEC=()
shopt -s nullglob
for t in "${TIERS[@]}"; do
    tdir="${SCRIPT_DIR}/tier${t}"
    [[ -d "$tdir" ]] || continue
    mapfile -t found < <(
        for f in "${tdir}"/t"${t}"_*.sh "${tdir}"/t"${t}"_*.mojo; do
            [[ -e "$f" ]] || continue
            echo "$f"
        done | LC_ALL=C sort
    )
    for f in "${found[@]+"${found[@]}"}"; do
        rel="${f#"${SCRIPT_DIR}/"}"
        if [[ -n "$FILTER" && "$rel" != *"$FILTER"* ]]; then
            continue
        fi
        if ! matches_phase "$f"; then
            continue
        fi
        if [[ "$f" == *.sh && ! -x "$f" ]]; then
            NONEXEC+=("$f")
            continue
        fi
        TESTS+=("$f")
    done
done
shopt -u nullglob

if [[ "$LIST_ONLY" -eq 1 ]]; then
    for f in "${TESTS[@]+"${TESTS[@]}"}"; do
        echo "${f#"${SCRIPT_DIR}/"}"
    done
    for f in "${NONEXEC[@]+"${NONEXEC[@]}"}"; do
        echo "${f#"${SCRIPT_DIR}/"} (NOT EXECUTABLE)"
    done
    exit 0
fi

if [[ "${#TESTS[@]}" -eq 0 && "${#NONEXEC[@]}" -eq 0 ]]; then
    echo "[ERROR] No tests matched (--tier ${TIER}, --phase ${PHASE}, --filter '${FILTER}')." >&2
    exit 1
fi

resolve_mojo_env || exit 1

# Only auto-generate build_stamp.mojo when absent; never overwrite an existing one.
STAMP_FILE="${ROOT}/src/flint/core/build_stamp.mojo"
if [[ ! -f "$STAMP_FILE" ]]; then
    stamp_commit="$(cd "$ROOT" && git rev-parse --short HEAD 2>/dev/null || echo dev)"
    stamp_mojo="$("$MOJO_BIN" --version 2>/dev/null | awk '{print $2}' || echo "1.2.0")"
    stamp_tmp="$(mktemp "${STAMP_FILE}.tmp.XXXXXX")"
    cat > "$stamp_tmp" <<EOF
"""Generated by tests/e2e_creative_3d/run_all.sh — build provenance stamp."""
comptime BUILD_COMMIT: String = "${stamp_commit}"
comptime BUILD_DIRTY: Bool = False
comptime BUILD_MOJO: String = "${stamp_mojo}"
EOF
    chmod 0644 "$stamp_tmp"
    mv -n "$stamp_tmp" "$STAMP_FILE" 2>/dev/null || true
    rm -f "$stamp_tmp"
fi

RUN_TMP="/tmp/flint_e2e_creative_3d_$$"
mkdir -p "${RUN_TMP}/bin" "${RUN_TMP}/logs" || exit 1
export FLINT_CREATIVE_E2E_TMP="$RUN_TMP"
export FLINT_STUDIO_E2E_TMP="$RUN_TMP"
export FLINT_CREATIVE_E2E_KEEP_TMP="$KEEP_TMP"
export FLINT_STUDIO_E2E_KEEP_TMP="$KEEP_TMP"
export E2E_MOJO_OPT="$OPT"

_runner_cleanup() {
    local rc=$?
    if [[ "$KEEP_TMP" -ne 1 && -n "${RUN_TMP:-}" && "$RUN_TMP" == /tmp/flint_e2e_creative_3d_* ]]; then
        rm -rf "$RUN_TMP"
    fi
    return "$rc"
}
trap _runner_cleanup EXIT

passed=0
failed=0
total=0
cases_passed=0
cases_failed=0

for f in "${NONEXEC[@]+"${NONEXEC[@]}"}"; do
    echo "[FAIL] ${f#"${SCRIPT_DIR}/"} (test script is not executable; chmod +x it)"
    failed=$((failed + 1))
    total=$((total + 1))
done

default_timeout_for_tier() {
    local tier="$1" kind="$2"
    if [[ "$kind" == sh ]]; then
        case "$tier" in
            1|2) echo 1200 ;;
            3) echo 1500 ;;
            *) echo 2400 ;;
        esac
        return
    fi
    case "$tier" in
        1|2) echo 180 ;;
        3) echo 300 ;;
        4) echo 600 ;;
        *) echo 180 ;;
    esac
}

_test_key() {
    local rel="${1#"${SCRIPT_DIR}/"}"
    local stem
    stem="$(basename "$1")"
    echo "${rel%%/*}_${stem%.*}"
}

_compile_test() {
    local test_file="$1" key
    key="$(_test_key "$test_file")"
    local tmp_bin="${RUN_TMP}/bin/${key}.tmp.$$" out_bin="${RUN_TMP}/bin/${key}"
    local compile_log="${RUN_TMP}/logs/${key}.compile.log"
    if ! "$MOJO_BIN" build -I "${ROOT}/src" -I "${ROOT}/tests" "$OPT" --fp-mode contract=off --Werror "$test_file" -o "$tmp_bin" >"$compile_log" 2>&1; then
        rm -f "$tmp_bin"
        return 1
    fi
    mv -f "$tmp_bin" "$out_bin"
}

if [[ "$JOBS" -gt 1 ]]; then
    has_mojo=0
    for test_file in "${TESTS[@]+"${TESTS[@]}"}"; do
        if [[ "$test_file" == *.mojo ]]; then
            has_mojo=1
            break
        fi
    done
    if [[ "$has_mojo" -eq 1 ]]; then
        echo "[e2e_creative_3d] Compiling .mojo tests (${OPT}, ${JOBS} parallel jobs)..."
        declare -a cpids=()
        for test_file in "${TESTS[@]+"${TESTS[@]}"}"; do
            [[ "$test_file" == *.mojo ]] || continue
            _compile_test "$test_file" &
            cpids+=($!)
            if [[ "${#cpids[@]}" -ge "$JOBS" ]]; then
                wait "${cpids[0]}" || true
                cpids=("${cpids[@]:1}")
            fi
        done
        for p in "${cpids[@]+"${cpids[@]}"}"; do
            wait "$p" || true
        done
    fi
fi

for test_file in "${TESTS[@]+"${TESTS[@]}"}"; do
    rel_path="${test_file#"${SCRIPT_DIR}/"}"
    tier_dir="${rel_path%%/*}"
    tier_num="${tier_dir#tier}"
    t_sec="${FLINT_CREATIVE_E2E_TIMEOUT:-$(default_timeout_for_tier "$tier_num" "${test_file##*.}")}"
    key="$(_test_key "$test_file")"
    run_log="${RUN_TMP}/logs/${key}.run.log"

    echo "=== Running ${rel_path} (timeout=${t_sec}s) ==="
    total=$((total + 1))

    if [[ "$test_file" == *.mojo ]]; then
        out_bin="${RUN_TMP}/bin/${key}"
        compile_log="${RUN_TMP}/logs/${key}.compile.log"
        if [[ "$JOBS" -le 1 ]]; then
            _compile_test "$test_file" || true
        fi
        if [[ ! -x "$out_bin" ]]; then
            tail -n 20 "$compile_log" >&2 || true
            echo "[FAIL] ${rel_path} (compile/contract pending)"
            failed=$((failed + 1))
            continue
        fi
        timeout -k 5 "$t_sec" "$out_bin" | tee "$run_log"
        rc="${PIPESTATUS[0]}"
    else
        timeout -k 5 "$t_sec" "$test_file" | tee "$run_log"
        rc="${PIPESTATUS[0]}"
    fi

    c_pass="$(grep -c '^\[CASE_PASS\]' "$run_log" || true)"
    c_fail="$(grep -c '^\[CASE_FAIL\]' "$run_log" || true)"
    cases_passed=$((cases_passed + c_pass))
    cases_failed=$((cases_failed + c_fail))

    if [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
        echo "[TIMEOUT] ${rel_path} exceeded ${t_sec}s (rc=${rc})"
        failed=$((failed + 1))
    elif [[ "$rc" -eq 0 && "$c_fail" -eq 0 ]]; then
        echo "[PASS] ${rel_path}"
        passed=$((passed + 1))
    elif [[ "$rc" -eq 0 && "$c_fail" -gt 0 ]]; then
        echo "[FAIL] ${rel_path} (case failures=${c_fail}, rc=0)"
        failed=$((failed + 1))
    elif [[ "$c_fail" -gt 0 ]]; then
        echo "[FAIL] ${rel_path} (rc=${rc}, case failures=${c_fail})"
        failed=$((failed + 1))
    else
        echo "[FAIL] ${rel_path} (rc=${rc})"
        failed=$((failed + 1))
    fi
done

echo "[SUMMARY] ${passed}/${total} passed (${failed} failed; cases: ${cases_passed}/$((cases_passed + cases_failed)) passed, ${cases_failed} failed)"
if [[ "$total" -gt 0 && "$failed" -eq 0 && "$cases_failed" -eq 0 ]]; then
    exit 0
fi
exit 1
