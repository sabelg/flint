#!/usr/bin/env bash
# PHASES: m5
# Tier 1 Feature Coverage: Area A7 — Roadmap, Art Cookbook, agent_launch Prompt, Showpieces & Golden PNGs (F23, F24)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t1_m5_docs"

if ! resolve_mojo_env; then
    record_case_fail "m5_docs_roadmap_and_art_recipes_present" "resolve_mojo_env failed"
    print_creative_summary
fi

mkdir -p "${TMPD}/bin" "${TMPD}/shots" "${TMPD}/probe"

test_case_docs_roadmap_and_art_recipes() {
    local roadmap="${ROOT}/docs/CREATIVE_3D_ROADMAP.md"
    local recipes="${ROOT}/docs/FLINT_ART_RECIPES.md"

    if [[ ! -f "$roadmap" ]]; then
        record_case_fail "m5_docs_roadmap_and_art_recipes_present" "missing docs/CREATIVE_3D_ROADMAP.md (pending M5)"
        return
    fi
    if [[ ! -f "$recipes" ]]; then
        record_case_fail "m5_docs_roadmap_and_art_recipes_present" "missing docs/FLINT_ART_RECIPES.md (pending M5)"
        return
    fi

    local check_err=""
    if ! check_err="$(python3 -B - "$roadmap" "$recipes" <<'PY' 2>&1
import sys
roadmap_p, recipes_p = sys.argv[1], sys.argv[2]
with open(roadmap_p, "r", encoding="utf-8") as f:
    r_txt = f.read()
with open(recipes_p, "r", encoding="utf-8") as f:
    c_txt = f.read()

if len(r_txt.splitlines()) < 30:
    raise SystemExit("CREATIVE_3D_ROADMAP.md too short (<30 lines)")
for kw in ("Phase 1", "Phase 2", "Phase 3", "Phase 4", "Phase 5", "Stage3D", "SurfaceShader"):
    if kw.lower() not in r_txt.lower():
        raise SystemExit(f"CREATIVE_3D_ROADMAP.md missing keyword: {kw}")

if len(c_txt.splitlines()) < 40:
    raise SystemExit("FLINT_ART_RECIPES.md too short (<40 lines)")
for kw in ("Stage3D", "scatter", "TexCanvas", "mat_", "SurfaceShader", "scene.batch_apply"):
    if kw not in c_txt:
        raise SystemExit(f"FLINT_ART_RECIPES.md missing keyword: {kw}")
PY
)"; then
        record_case_fail "m5_docs_roadmap_and_art_recipes_present" "$check_err"
        return
    fi

    record_case_pass "m5_docs_roadmap_and_art_recipes_present"
}

test_case_agent_launch_references_creative_tools() {
    local probe_src="${TMPD}/probe/agent_launch_probe.mojo"
    local probe_bin="${TMPD}/bin/agent_launch_probe"
    local probe_log="${TMPD}/probe/compile.log"

    cat >"$probe_src" <<'MOJO'
from flint.studio.agent_launch import (
    ROLE_LOOKDEV_ARTIST,
    ROLE_SCENE_BUILDER,
    session_preamble,
)


def main() raises:
    var sb = session_preamble(ROLE_SCENE_BUILDER, "/tmp/proj")
    var ld = session_preamble(ROLE_LOOKDEV_ARTIST, "/tmp/proj")
    var combined = sb + "\n" + ld
    var required: List[String] = [
        "FLINT_ART_RECIPES.md",
        "flint.sketch",
        "SurfaceShader",
        "scene.set_mood",
        "render.set_atmosphere",
        "procedural.create_mesh",
        "material.create_procedural",
        "light.spawn",
        "camera.set_view",
        "scene.batch_apply",
    ]
    for i in range(len(required)):
        if required[i] not in combined:
            raise Error("agent_launch session_preamble missing: " + required[i])
MOJO

    local rc=0
    "$MOJO_BIN" build -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror \
        "$probe_src" -o "$probe_bin" >"$probe_log" 2>&1 || rc=$?
    if [[ "$rc" -ne 0 || ! -x "$probe_bin" ]]; then
        record_case_fail "m5_agent_launch_references_creative_tools" "agent_launch_probe failed compile (rc=${rc}): $(tail -n 8 "$probe_log" | tr '\n' ' ')"
        return
    fi

    local run_rc=0
    local run_out=""
    run_out="$(timeout -k 5 30 "$probe_bin" 2>&1)" || run_rc=$?
    if [[ "$run_rc" -ne 0 ]]; then
        record_case_fail "m5_agent_launch_references_creative_tools" "agent_launch probe failed (pending M5): ${run_out}"
        return
    fi
    record_case_pass "m5_agent_launch_references_creative_tools"
}

SKETCH_FILES=()
COMPILE_BINS=()

test_case_examples_sketches_count_and_line_budget() {
    # The seven numbered M5 recipes each ship a matching reference image.
    SKETCH_FILES=(
        "${ROOT}/examples/sketches/01_hello_stage.mojo"
        "${ROOT}/examples/sketches/02_landscape_arch.mojo"
        "${ROOT}/examples/sketches/03_procedural_materials.mojo"
        "${ROOT}/examples/sketches/04_neon_rain_alley.mojo"
        "${ROOT}/examples/sketches/05_crystal_cavern.mojo"
        "${ROOT}/examples/sketches/06_toon_island_diorama.mojo"
        "${ROOT}/examples/sketches/07_surface_shader_gallery.mojo"
    )

    local golden_dir="${ROOT}/examples/sketches/golden"
    if [[ ! -d "$golden_dir" ]]; then
        record_case_fail "m5_examples_sketches_count_and_line_budget" "missing examples/sketches/golden/ directory (pending M5)"
        return
    fi

    local f lines base stem g1 g2 golden_png
    for f in "${SKETCH_FILES[@]}"; do
        base="$(basename "$f")"
        stem="${base%.mojo}"
        if [[ ! -f "$f" ]]; then
            record_case_fail "m5_examples_sketches_count_and_line_budget" "missing showpiece: ${base}"
            return
        fi
        lines="$(wc -l < "$f" | tr -d ' ')"
        if [[ "$lines" -gt 120 ]]; then
            record_case_fail "m5_examples_sketches_count_and_line_budget" "${base} has ${lines} lines (> 120 compact budget)"
            return
        fi
        g1="${golden_dir}/${stem}.png"
        g2="${golden_dir}/${stem}_golden.png"
        if [[ -f "$g1" ]]; then
            golden_png="$g1"
        elif [[ -f "$g2" ]]; then
            golden_png="$g2"
        else
            record_case_fail "m5_examples_sketches_count_and_line_budget" "missing golden PNG for ${base} in examples/sketches/golden/"
            return
        fi
        if ! validate_png_non_blank "$golden_png" 320 180 16 --ignore-alpha >/dev/null 2>&1; then
            record_case_fail "m5_examples_sketches_count_and_line_budget" "golden PNG invalid/blank: ${golden_png}"
            return
        fi
    done

    record_case_pass "m5_examples_sketches_count_and_line_budget"
}

test_case_showpieces_compile_strict_werror() {
    if [[ "${#SKETCH_FILES[@]}" -ne 7 ]]; then
        record_case_fail "m5_showpieces_compile_strict_werror" "expected the seven M5 showpiece sketches"
        return
    fi
    local opt="${E2E_MOJO_OPT:--O3}"
    local f base stem out_bin clog rc
    for f in "${SKETCH_FILES[@]}"; do
        base="$(basename "$f")"
        stem="${base%.mojo}"
        out_bin="${TMPD}/bin/${stem}"
        clog="${TMPD}/${stem}.compile.log"
        rc=0
        timeout -k 5 "${FLINT_CREATIVE_COMPILE_TIMEOUT:-180}" "$MOJO_BIN" build -I "${ROOT}/src" "$opt" --fp-mode contract=off --Werror \
            "$f" -o "$out_bin" >"$clog" 2>&1 || rc=$?
        if [[ "$rc" -ne 0 || ! -x "$out_bin" ]]; then
            record_case_fail "m5_showpieces_compile_strict_werror" "${base} failed --Werror compile (rc=${rc}): $(tail -n 8 "$clog" | tr '\n' ' ')"
            return
        fi
        COMPILE_BINS+=("$out_bin")
    done
    record_case_pass "m5_showpieces_compile_strict_werror"
}

test_case_showpieces_headless_shots_render() {
    if [[ "${#COMPILE_BINS[@]}" -ne 7 ]]; then
        record_case_fail "m5_showpieces_headless_shots_render" "showpiece binaries not built (pending M5)"
        return
    fi
    local bin stem shot_png rc rlog
    for bin in "${COMPILE_BINS[@]}"; do
        stem="$(basename "$bin")"
        shot_png="${TMPD}/shots/${stem}.png"
        rlog="${TMPD}/shots/${stem}.log"
        rc=0
        (cd "${TMPD}/shots" && timeout -k 5 120 "$bin" --shots --out "$shot_png" >"$rlog" 2>&1) || rc=$?
        if [[ "$rc" -ne 0 ]] || ! validate_png_non_blank "$shot_png" 320 180 16 --ignore-alpha >/dev/null 2>&1; then
            record_case_fail "m5_showpieces_headless_shots_render" "${stem} --shots failed (rc=${rc})"
            return
        fi
    done
    record_case_pass "m5_showpieces_headless_shots_render"
}

test_case_docs_roadmap_and_art_recipes
test_case_agent_launch_references_creative_tools
test_case_examples_sketches_count_and_line_budget
test_case_showpieces_compile_strict_werror
test_case_showpieces_headless_shots_render

print_creative_summary
