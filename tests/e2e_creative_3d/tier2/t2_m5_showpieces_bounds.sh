#!/usr/bin/env bash
# PHASES: m5
# Tier 2 Boundary & Negative E2E Suite: Showpieces, Cookbook, Roadmap & Golden PNG Bounds (Area A7)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${ROOT}/tests/e2e_creative_3d/common/creative_helpers.sh"

make_isolated_tmp "flint_t2_m5_showpieces"
if ! resolve_mojo_env; then
    record_case_fail "m5_showpieces_toolchain" "resolve_mojo_env failed"
    print_creative_summary
fi

# ---------------------------------------------------------------------------
# Case 1: Showpiece count (6..8), line budgets, zero external assets, docs & agent_launch
# ---------------------------------------------------------------------------
case_showpieces_count_line_budget_and_docs() {
    local sketches_dir="${ROOT}/examples/sketches"
    if [[ ! -d "$sketches_dir" ]]; then
        record_case_fail "m5_showpieces_count_line_budget_and_docs" "missing examples/sketches/"
        return
    fi

    mapfile -t sketch_files < <(find "$sketches_dir" -maxdepth 1 -type f -name '*.mojo' | LC_ALL=C sort)
    local count="${#sketch_files[@]}"
    if [[ "$count" -lt 6 || "$count" -gt 8 ]]; then
        record_case_fail "m5_showpieces_count_line_budget_and_docs" "expected 6..8 showpieces in examples/sketches/, found ${count}"
        return
    fi

    local f bname lines
    for f in "${sketch_files[@]}"; do
        bname="$(basename "$f")"
        lines="$(wc -l < "$f")"
        if [[ "$bname" == "01_hello_stage.mojo" ]]; then
            if [[ "$lines" -lt 40 || "$lines" -gt 100 ]]; then
                record_case_fail "m5_showpieces_count_line_budget_and_docs" "${bname} has ${lines} lines (expected 40..100)"
                return
            fi
        else
            if [[ "$lines" -lt 50 || "$lines" -gt 100 ]]; then
                record_case_fail "m5_showpieces_count_line_budget_and_docs" "${bname} has ${lines} lines (expected 50..100)"
                return
            fi
        fi
        # Ensure zero external .glb/.png asset dependencies inside showpieces
        if grep -qE '\.(glb|gltf|png|jpg|jpeg)["'\'']' "$f"; then
            record_case_fail "m5_showpieces_count_line_budget_and_docs" "${bname} references external .glb/.png asset"
            return
        fi
    done

    # Verify docs/FLINT_ART_RECIPES.md, docs/CREATIVE_3D_ROADMAP.md, and agent_launch.mojo
    local recipes="${ROOT}/docs/FLINT_ART_RECIPES.md"
    local roadmap="${ROOT}/docs/CREATIVE_3D_ROADMAP.md"
    local agent_launch="${ROOT}/src/flint/studio/agent_launch.mojo"

    if [[ ! -s "$recipes" ]]; then
        record_case_fail "m5_showpieces_count_line_budget_and_docs" "missing or empty docs/FLINT_ART_RECIPES.md"
        return
    fi
    if [[ ! -s "$roadmap" ]]; then
        record_case_fail "m5_showpieces_count_line_budget_and_docs" "missing or empty docs/CREATIVE_3D_ROADMAP.md"
        return
    fi
    if ! grep -q "FLINT_ART_RECIPES" "$agent_launch" || ! grep -q "flint.sketch" "$agent_launch"; then
        record_case_fail "m5_showpieces_count_line_budget_and_docs" "agent_launch.mojo does not reference FLINT_ART_RECIPES.md and flint.sketch"
        return
    fi

    record_case_pass "m5_showpieces_count_line_budget_and_docs"
}

# ---------------------------------------------------------------------------
# Case 2: Golden PNGs exist for every showpiece, valid PNG structure & non-blank
# ---------------------------------------------------------------------------
case_golden_pngs_valid_and_non_blank() {
    local sketches_dir="${ROOT}/examples/sketches"
    local golden_dir="${sketches_dir}/golden"
    if [[ ! -d "$golden_dir" ]]; then
        record_case_fail "m5_golden_pngs_valid_and_non_blank" "missing examples/sketches/golden/"
        return
    fi

    mapfile -t sketch_files < <(find "$sketches_dir" -maxdepth 1 -type f -name '*.mojo' | LC_ALL=C sort)
    if [[ "${#sketch_files[@]}" -lt 6 ]]; then
        record_case_fail "m5_golden_pngs_valid_and_non_blank" "fewer than 6 showpieces to match against golden PNGs (${#sketch_files[@]})"
        return
    fi

    local f stem gpng
    for f in "${sketch_files[@]}"; do
        stem="$(basename "$f" .mojo)"
        gpng="${golden_dir}/${stem}.png"
        if [[ ! -s "$gpng" ]]; then
            record_case_fail "m5_golden_pngs_valid_and_non_blank" "missing or empty golden PNG: ${gpng}"
            return
        fi
        if ! validate_png_non_blank "$gpng" 64 64 8 --ignore-alpha --min-variance 1.0 >/dev/null 2>&1; then
            record_case_fail "m5_golden_pngs_valid_and_non_blank" "golden PNG failed non-blank validation: ${gpng}"
            return
        fi
    done

    record_case_pass "m5_golden_pngs_valid_and_non_blank"
}

# ---------------------------------------------------------------------------
# Case 3: Compile & render each showpiece (--shots + --headless-smoke) and bound-check vs golden
# ---------------------------------------------------------------------------
case_showpieces_compile_render_and_smoke() {
    local sketches_dir="${ROOT}/examples/sketches"
    local golden_dir="${sketches_dir}/golden"
    mapfile -t sketch_files < <(find "$sketches_dir" -maxdepth 1 -type f -name '*.mojo' | LC_ALL=C sort)
    if [[ "${#sketch_files[@]}" -lt 6 || ! -d "$golden_dir" ]]; then
        record_case_fail "m5_showpieces_compile_render_and_smoke" "showpieces or golden directory incomplete (<6 sketches or missing golden/)"
        return
    fi

    local f stem bin shot gpng smoke_done=0
    for f in "${sketch_files[@]}"; do
        stem="$(basename "$f" .mojo)"
        bin="${TMPD}/bin/${stem}"
        shot="${TMPD}/shots/${stem}.png"
        gpng="${golden_dir}/${stem}.png"
        mkdir -p "${TMPD}/shots"

        if ! timeout -k 5 180 "$MOJO_BIN" build "$f" \
            -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror \
            -o "$bin" >"${TMPD}/${stem}.compile.log" 2>&1; then
            record_case_fail "m5_showpieces_compile_render_and_smoke" "failed --Werror compile for ${stem}.mojo"
            return
        fi

        local rc=0
        timeout -k 5 120 "$bin" --shots --out "$shot" >"${TMPD}/${stem}.run.log" 2>&1 || rc=$?
        if [[ "$rc" -ne 0 ]]; then
            record_case_fail "m5_showpieces_compile_render_and_smoke" "${stem} --shots failed (rc=${rc})"
            return
        fi

        if ! validate_png_non_blank "$shot" 64 64 8 --ignore-alpha --min-variance 1.0 >/dev/null 2>&1; then
            record_case_fail "m5_showpieces_compile_render_and_smoke" "${stem} rendered shot failed non-blank check"
            return
        fi

        # Verify dimensions match golden PNG and pixel diff stays within 5% at tolerance 12
        if ! python3 -B - "$shot" "$gpng" "${CREATIVE_COMMON_DIR}" <<'PY'
import json, subprocess, sys
shot, golden, cdir = sys.argv[1:4]
p1 = json.loads(subprocess.check_output([sys.executable, "-B", f"{cdir}/png_inspect.py", "check-nonblank", shot, "64", "64", "4", "--ignore-alpha", "--json"]))
p2 = json.loads(subprocess.check_output([sys.executable, "-B", f"{cdir}/png_inspect.py", "check-nonblank", golden, "64", "64", "4", "--ignore-alpha", "--json"]))
if (p1["width"], p1["height"]) != (p2["width"], p2["height"]):
    raise SystemExit(f"dimension mismatch: shot={p1['width']}x{p1['height']} vs golden={p2['width']}x{p2['height']}")
proc = subprocess.run([sys.executable, "-B", f"{cdir}/png_inspect.py", "check-diff", shot, golden, "0.05", "--tolerance", "12", "--ignore-alpha", "--json"], capture_output=True, text=True)
if proc.returncode == 0:
    raise SystemExit(f"rendered shot diverged >=5% from golden: {proc.stdout.strip()}")
if proc.returncode not in (0, 1):
    raise SystemExit(f"png_inspect error rc={proc.returncode}: {proc.stderr.strip()}")
PY
        then
            record_case_fail "m5_showpieces_compile_render_and_smoke" "${stem} shot mismatched golden PNG bounds"
            return
        fi

        if [[ "$smoke_done" -eq 0 ]]; then
            local smoke_png="${TMPD}/shots/${stem}_smoke.png"
            local rc_smoke=0
            timeout -k 5 120 "$bin" --headless-smoke --out "$smoke_png" >"${TMPD}/${stem}.smoke.log" 2>&1 || rc_smoke=$?
            if [[ "$rc_smoke" -ne 0 ]] || ! validate_png_non_blank "$smoke_png" 64 64 4 --ignore-alpha >/dev/null 2>&1; then
                record_case_fail "m5_showpieces_compile_render_and_smoke" "${stem} --headless-smoke failed"
                return
            fi
            smoke_done=1
        fi
    done

    record_case_pass "m5_showpieces_compile_render_and_smoke"
}

case_showpieces_count_line_budget_and_docs
case_golden_pngs_valid_and_non_blank
case_showpieces_compile_render_and_smoke

print_creative_summary
