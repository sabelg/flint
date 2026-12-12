#!/usr/bin/env bash
# PHASES: m1,m2,m3,m5
# Tier 4 Scenario 7: Verify all 6-8 `examples/sketches/*.mojo` showpieces are compact,
# compile with `--Werror`, render non-blank `--shots` PNGs, and match `examples/sketches/golden/*.png`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t4_m5_examples"

if ! resolve_mojo_env; then
    record_case_fail "examples_mojo_toolchain" "failed to resolve Mojo 1.2 toolchain"
    print_creative_summary
fi

SKETCH_DIR="${ROOT}/examples/sketches"
GOLDEN_DIR="${SKETCH_DIR}/golden"
mkdir -p "${TMPD}/bin" "${TMPD}/shots" "${TMPD}/logs"

declare -a SKETCHES=()
if [[ -d "$SKETCH_DIR" ]]; then
    shopt -s nullglob
    mapfile -t SKETCHES < <(
        for f in "${SKETCH_DIR}"/*.mojo; do
            [[ -e "$f" ]] || continue
            echo "$f"
        done | LC_ALL=C sort
    )
    shopt -u nullglob
fi

sketch_count="${#SKETCHES[@]}"
if [[ "$sketch_count" -ge 6 && "$sketch_count" -le 8 ]]; then
    record_case_pass "examples_sketches_count_6_to_8"
else
    record_case_fail "examples_sketches_count_6_to_8" \
        "expected 6..8 *.mojo files in examples/sketches/, found ${sketch_count}"
fi

if [[ -d "$GOLDEN_DIR" ]]; then
    record_case_pass "examples_golden_dir_exists"
else
    record_case_fail "examples_golden_dir_exists" \
        "missing golden directory: examples/sketches/golden/"
fi

check_golden_within_tolerance() {
    local actual_png="$1"
    local golden_png="$2"
    local diff_json=""
    local rc=0
    set +e
    diff_json="$(python3 -B "${CREATIVE_COMMON_DIR}/png_inspect.py" \
        check-diff "$actual_png" "$golden_png" 0.0 --tolerance 4 --ignore-alpha --json 2>&1)"
    rc=$?
    set -e
    if [[ "$rc" -ne 0 ]]; then
        echo "png_inspect check-diff failed (rc=${rc}): ${diff_json}"
        return 1
    fi
    local eval_msg=""
    set +e
    eval_msg="$(python3 -B - "$diff_json" <<'PY'
import json
import sys

raw = sys.argv[1].strip().splitlines()[-1] if sys.argv[1].strip() else "{}"
data = json.loads(raw)
if not data.get("ok"):
    print(f"diff check not ok: {data}")
    sys.exit(1)
diff_frac = float(data.get("diff_frac", 1.0))
if diff_frac > 0.02:
    print(
        f"diff_frac={diff_frac:.6f} > 0.02 "
        f"(differing_pixels={data.get('differing_pixels')}/{data.get('pixel_count')}, "
        f"max_channel_diff={data.get('max_channel_diff')})"
    )
    sys.exit(1)
print(
    f"matched {data.get('width')}x{data.get('height')} "
    f"diff_frac={diff_frac:.6f} max_channel_diff={data.get('max_channel_diff')}"
)
PY
)"
    rc=$?
    set -e
    echo "$eval_msg"
    return "$rc"
}

for sketch in "${SKETCHES[@]+"${SKETCHES[@]}"}"; do
    stem="$(basename "$sketch" .mojo)"
    line_count="$(wc -l < "$sketch" | tr -d '[:space:]')"
    if [[ "$line_count" -gt 0 && "$line_count" -le 150 ]]; then
        record_case_pass "sketch_${stem}_compact"
    else
        record_case_fail "sketch_${stem}_compact" \
            "line_count=${line_count} outside 1..150"
    fi

    bin_path="${TMPD}/bin/${stem}"
    compile_log="${TMPD}/logs/${stem}_compile.log"
    compiled=0
    if "$MOJO_BIN" build -I "${ROOT}/src" -I "${ROOT}/tests" \
        "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror \
        "$sketch" -o "$bin_path" >"$compile_log" 2>&1; then
        record_case_pass "sketch_${stem}_compile_werror"
        compiled=1
    else
        err_tail="$(tail -n 6 "$compile_log" | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g')"
        record_case_fail "sketch_${stem}_compile_werror" "compile failed: ${err_tail}"
    fi

    shot_png="${TMPD}/shots/${stem}.png"
    run_log="${TMPD}/logs/${stem}_run.log"
    shot_ok=0
    if [[ "$compiled" -eq 1 ]]; then
        set +e
        timeout -k 5 180 "$bin_path" --shots --out "$shot_png" >"$run_log" 2>&1
        run_rc=$?
        set -e
        if [[ "$run_rc" -ne 0 ]]; then
            err_tail="$(tail -n 6 "$run_log" | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g')"
            record_case_fail "sketch_${stem}_shot_non_blank" "run failed (rc=${run_rc}): ${err_tail}"
        elif [[ ! -f "$shot_png" ]]; then
            record_case_fail "sketch_${stem}_shot_non_blank" "missing rendered shot: ${shot_png}"
        else
            set +e
            nb_out="$(validate_png_non_blank "$shot_png" 64 64 4 --ignore-alpha --json 2>&1)"
            nb_rc=$?
            set -e
            if [[ "$nb_rc" -eq 0 ]]; then
                record_case_pass "sketch_${stem}_shot_non_blank"
                shot_ok=1
            else
                record_case_fail "sketch_${stem}_shot_non_blank" "PNG check failed: ${nb_out}"
            fi
        fi
    else
        record_case_fail "sketch_${stem}_shot_non_blank" "skipped because compile failed"
    fi

    golden_png="${GOLDEN_DIR}/${stem}.png"
    if [[ ! -f "$golden_png" && -f "${GOLDEN_DIR}/${stem}_golden.png" ]]; then
        golden_png="${GOLDEN_DIR}/${stem}_golden.png"
    fi
    if [[ ! -f "$golden_png" ]]; then
        record_case_fail "sketch_${stem}_golden_match" "missing golden PNG: examples/sketches/golden/${stem}.png"
    elif [[ "$shot_ok" -ne 1 ]]; then
        record_case_fail "sketch_${stem}_golden_match" "skipped because rendered shot failed"
    else
        set +e
        g_nb_out="$(validate_png_non_blank "$golden_png" 64 64 4 --ignore-alpha --json 2>&1)"
        g_nb_rc=$?
        set -e
        if [[ "$g_nb_rc" -ne 0 ]]; then
            record_case_fail "sketch_${stem}_golden_match" "golden PNG invalid/blank: ${g_nb_out}"
        else
            set +e
            cmp_msg="$(check_golden_within_tolerance "$shot_png" "$golden_png")"
            cmp_rc=$?
            set -e
            if [[ "$cmp_rc" -eq 0 ]]; then
                record_case_pass "sketch_${stem}_golden_match"
            else
                record_case_fail "sketch_${stem}_golden_match" "$cmp_msg"
            fi
        fi
    fi
done

print_creative_summary
