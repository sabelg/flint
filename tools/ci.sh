#!/usr/bin/env bash
# CPU-only CI subset of `tools/flint.sh gate`.
#
# The full gate needs a Vulkan GPU, a display and ~50 minutes of serial work. This script runs the part
# that is meaningful on a plain Linux box (e.g. a GitHub-hosted ubuntu runner):
#
#   1. Zero-Game-Leak gate        (`tools/sync_from_deepsong.sh --verify`)
#   2. --Werror -O3 builds          every core test binary, through `tools/flint.sh build`
#                                   (same flags, cache and output paths as the gate)
#   3. Suites, in parallel, each in its own process with a log under build/ci-logs/:
#        - CPU suites + every tests/test_flint_v5_*.mojo, with Vulkan and the display hidden
#        - Vulkan suites (test_flint, test_e2e) on Mesa lavapipe when it is installed, else build-only
#        - Studio suites: the editor-model suites (STUDIO_TEST_SUITES in tools/flint.sh, built
#          at -O1 like the gate, including test_studio_agent_hardening) and the profile-compare CLI test, headless
#
# Usage: bash tools/ci.sh [--jobs N] [--build-only] [--list] [--studio | --no-studio] [--pr-fast] [--base REF]
#        --studio     only the Studio group (build + run); --no-studio skips it
#        --pr-fast    <15m PR CI mode: uses `flint ci-plan` impact filtering + bridge parity + fuzz + FLIP + live-MCP/perf checks
#        --base REF   git ref for `--pr-fast` impact diff (default: HEAD~1)
# Env:   FLINT_CI_JOBS        parallel compile jobs (default: min(8, nproc/2), at least 1)
#        FLINT_CI_RUN_JOBS    max concurrent test suites (default: nproc)
#        FLINT_CI_HIDE_GPU=0  run the CPU suites with the host's Vulkan and display visible
#        FLINT_CI_VULKAN=0    never run the Vulkan suites (build them only)
#        FLINT_CI_SUITES      space-separated subset of suite names to run (see --list)
#        FLINT_CI_LIVE_MCP=1  force `tools/flint_bench.py --mode live-mcp` on Lavapipe
#        FLINT_CPU_SHARD / FLINT_CPU_SHARDS  zero-based group and total for --no-studio
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Suites run with Vulkan, MAX GPU and the display hidden (they pass on a GPU-less box and exercise
# the CPU fallbacks). Every tests/test_flint_v5_*.mojo is added automatically below, minus V5_EXCLUDE.
#   name                  command (relative to the repo root)
CPU_SUITES=(
    "embedded_ide          build/flint-embedded-ide-test"
    "hygiene_cooker        build/flint-hygiene-cooker-test"
    "v6_build_dx_ci        build/flint-v6-build-dx-ci-test"
    "cycles                build/flint-cycles-test"
    "studio_ide_launcher   tests/test_studio_ide.sh"
)
V5_EXCLUDE=()   # v5 suite basenames that must not run here (none today)

# Studio group: STUDIO_TEST_SUITES from tools/flint.sh (built at -O1 by `flint.sh test studio
# --build-only`) plus the profile-compare CLI test. Run headless like the CPU suites.
STUDIO_SUITES=()
if [[ -z "${FLINT_STUDIO_SHARDS:-}" || "${FLINT_STUDIO_SHARD:-}" == 0 ]]; then
    STUDIO_SUITES+=("studio_profile_compare  tests/test_studio_profile_compare.sh")
fi
mapfile -t _studio_names < <(bash "${ROOT}/tools/flint.sh" test --list-studio-suites)
if [[ "${#_studio_names[@]}" -eq 0 ]]; then
    echo "[CI] ERROR: failed to query STUDIO_TEST_SUITES from tools/flint.sh" >&2
    exit 1
fi
for _n in "${_studio_names[@]}"; do
    STUDIO_SUITES+=("${_n#test_}  build/studio-tests/${_n}")
done

# Suites that need a working Vulkan device: they assert `FlintAaaVulkanRenderer.active`
# (tests/test_flint.mojo, suites V12-V15) or crash without one (tests/test_e2e.mojo: index out of
# bounds in render/aaa_renderer.mojo when the renderer is inactive). They pass on Mesa's lavapipe
# software ICD, so they run when lvp_icd.json is installed (apt: mesa-vulkan-drivers) and are
# build-only otherwise. FLINT_CI_VULKAN=0 forces build-only.
VULKAN_SUITES=(
    "unit_vulkan           build/flint-test"
    "e2e                   build/flint-e2e"
)
LVP_ICD_CANDIDATES=(/usr/share/vulkan/icd.d/lvp_icd.json /usr/share/vulkan/icd.d/lvp_icd.x86_64.json
                    /usr/share/vulkan/icd.d/lvp_icd.aarch64.json /etc/vulkan/icd.d/lvp_icd.json)

# Keep the unit, Vulkan and JIT builds together in group zero. Distribute
# the independent v5 binaries round-robin across the remaining runners.
# The build and the test runner consume the same selection.
cpu_shard=-1
if [[ -n "${FLINT_CPU_SHARD:-}${FLINT_CPU_SHARDS:-}" ]]; then
    if [[ ! "${FLINT_CPU_SHARD:-}" =~ ^(0|[1-9][0-9]*)$ ||
          ! "${FLINT_CPU_SHARDS:-}" =~ ^[1-9][0-9]*$ ]] ||
       (( FLINT_CPU_SHARDS < 2 || FLINT_CPU_SHARD >= FLINT_CPU_SHARDS )); then
        echo "[CI] Invalid FLINT_CPU_SHARD / FLINT_CPU_SHARDS" >&2
        exit 2
    fi
    cpu_shard=$FLINT_CPU_SHARD
    if (( cpu_shard > 0 )); then
        CPU_SUITES=()
        VULKAN_SUITES=()
    fi
fi
versioned_tests=()
v5_index=0
for src in tests/test_flint_v*_*.mojo; do
    [[ -f "$src" ]] || continue
    if [[ "$src" == tests/test_flint_v5_* ]]; then
        if (( cpu_shard >= 0 )); then
            owner=$((1 + v5_index % (FLINT_CPU_SHARDS - 1)))
            v5_index=$((v5_index + 1))
            (( cpu_shard == owner )) || continue
        fi
    elif (( cpu_shard > 0 )); then
        continue
    fi
    versioned_tests+=("$src")
done
if (( cpu_shard > 0 && ${#versioned_tests[@]} == 0 )); then
    echo "[CI] CPU shard has no tests" >&2
    exit 2
fi

jobs="${FLINT_CI_JOBS:-}"
build_only=0
studio=1    # 1: everything, 0: --no-studio, 2: --studio (Studio group only)
pr_fast=0
pr_base="${FLINT_CI_BASE:-HEAD~1}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -j|--jobs) jobs="${2:-}"; shift 2 ;;
        --build-only) build_only=1; shift ;;
        --studio) studio=2; shift ;;
        --no-studio) studio=0; shift ;;
        --pr-fast) pr_fast=1; shift ;;
        --base) pr_base="${2:-HEAD~1}"; shift 2 ;;
        --list)
            printf 'CPU suites:\n'
            printf '  %s\n' "${CPU_SUITES[@]}" "${versioned_tests[@]}"
            printf 'Vulkan suites (lavapipe if installed, else build only):\n'
            if (( ${#VULKAN_SUITES[@]} )); then printf '  %s\n' "${VULKAN_SUITES[@]}"; fi
            printf 'Studio suites (headless, -O1):\n'; printf '  %s\n' "${STUDIO_SUITES[@]}"
            exit 0 ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "[CI] Unknown option: $1" >&2; exit 2 ;;
    esac
done
if (( cpu_shard >= 0 && (studio != 0 || pr_fast != 0) )); then
    echo "[CI] CPU shards require --no-studio and cannot use --pr-fast" >&2
    exit 2
fi
if [[ -z "$jobs" ]]; then
    ncpu="$(nproc 2>/dev/null || echo 2)"
    jobs=$(( ncpu / 2 ))
    (( jobs > 8 )) && jobs=8
    (( jobs < 1 )) && jobs=1
fi

LOG_DIR="${ROOT}/build/ci-logs"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR"/*.log
t_start=$SECONDS
fail=0

stamp() { printf '[CI %4ds] %s\n' "$(( SECONDS - t_start ))" "$*"; }

# ---------------------------------------------------------------------------
# 1. Zero-Game-Leak & Anti-Orphan Test gates (cheap, no compiler)
# ---------------------------------------------------------------------------
stamp "Zero-Game-Leak gate"
if ! bash tools/sync_from_deepsong.sh --verify > "$LOG_DIR/leak_gate.log" 2>&1; then
    cat "$LOG_DIR/leak_gate.log"
    stamp "FAIL leak gate"
    exit 1
fi
tail -n 1 "$LOG_DIR/leak_gate.log"

stamp "Anti-orphan test check"
if ! bash tools/flint.sh test --check-orphans > "$LOG_DIR/orphan_gate.log" 2>&1; then
    cat "$LOG_DIR/orphan_gate.log"
    stamp "FAIL anti-orphan test check"
    exit 1
fi
tail -n 1 "$LOG_DIR/orphan_gate.log"

stamp "Stage3D <-> guest bridge parity check"
if ! python3 tools/gen_sketch_bridge.py --check > "$LOG_DIR/bridge_parity.log" 2>&1; then
    cat "$LOG_DIR/bridge_parity.log"
    stamp "FAIL Stage3D bridge parity check"
    exit 1
fi
tail -n 1 "$LOG_DIR/bridge_parity.log"

# ---------------------------------------------------------------------------
# 1a. Upfront strict precompiled layer cache check (both full CI and --pr-fast, #107)
# ---------------------------------------------------------------------------
if [[ "${FLINT_USE_MOJOPKG:-1}" == "1" ]]; then
    stamp "Bootstrapping & verifying precompiled layer cache (flint.sh pkg-cache --strict && pkg-cache --verify --strict)"
    if ! (bash "${ROOT}/tools/flint.sh" pkg-cache --strict && bash "${ROOT}/tools/flint.sh" pkg-cache --verify --strict) > "$LOG_DIR/pkg_cache.log" 2>&1; then
        cat "$LOG_DIR/pkg_cache.log"
        stamp "FAIL pkg-cache --strict --verify (refusing silent source-mode fallback)"
        exit 1
    fi
    tail -n 4 "$LOG_DIR/pkg_cache.log"
fi

# ---------------------------------------------------------------------------
# 1b. PR-fast (<15m) Honest CI mode powered by `flint ci-plan`
# ---------------------------------------------------------------------------
if [[ "$pr_fast" -eq 1 ]]; then
    stamp "Computing <15m PR CI plan (flint ci-plan --base ${pr_base})"
    python3 tools/flint_cli.py ci-plan --base "$pr_base" --json > "$LOG_DIR/ci_plan.json"
    python3 tools/flint_cli.py ci-plan --base "$pr_base"

    # Run Pure-Mojo deterministic decoder fuzzer (fast corpus + mutation check; fail-closed on empty corpus)
    stamp "Running Pure-Mojo decoder fuzzer (flint fuzz --iters 64, FLINT_FUZZ_REQUIRE_CORPUS=1)"
    if ! FLINT_FUZZ_REQUIRE_CORPUS=1 python3 tools/flint_cli.py fuzz --iters 64 --target all > "$LOG_DIR/fuzz.log" 2>&1; then
        cat "$LOG_DIR/fuzz.log"
        stamp "FAIL decoder fuzzing"
        exit 1
    fi
    tail -n 1 "$LOG_DIR/fuzz.log"

    # Honest Pure-Mojo FLIP visual check: render a real Lavapipe candidate when none is pre-supplied,
    # and compare against the golden reference; NEVER compare a golden PNG against itself.
    _flip_ref="${FLINT_PR_FLIP_REF:-${ROOT}/tests/golden/shots/flint_spark.png}"
    _flip_cand="${FLINT_PR_FLIP_CANDIDATE:-}"
    if [[ -z "$_flip_cand" && -f "$_flip_ref" ]]; then
        _flip_lvp=""
        for _c in "${LVP_ICD_CANDIDATES[@]}"; do [[ -f "$_c" ]] && { _flip_lvp="$_c"; break; }; done
        if [[ -n "$_flip_lvp" ]]; then
            _flip_cand="${ROOT}/build/shots/pr_fast_spark.png"
            mkdir -p "${ROOT}/build/shots"
            stamp "Rendering real Lavapipe candidate frame -> ${_flip_cand#${ROOT}/}"
            _spark_env=(env -u WAYLAND_DISPLAY -u DISPLAY VK_ICD_FILENAMES="$_flip_lvp" VK_DRIVER_FILES="$_flip_lvp" FLINT_HEADLESS=1)
            _spark_cmd=("${ROOT}/build/flint-spark" --shots --profiler-sample-us 91 205 --out "$_flip_cand")
            if bash "${ROOT}/tools/flint.sh" build spark > "$LOG_DIR/flip_render_build.log" 2>&1 \
                && "${_spark_env[@]}" "${_spark_cmd[@]}" > "$LOG_DIR/flip_render.log" 2>&1 \
                && [[ -f "$_flip_cand" ]]; then
                export FLINT_PR_FLIP_CANDIDATE="$_flip_cand"
            else
                if [[ "${FLINT_STRICT_GOLDEN:-0}" == "1" ]]; then
                    cat "$LOG_DIR/flip_render_build.log" "$LOG_DIR/flip_render.log" 2>/dev/null || true
                    if [[ -x "${_spark_cmd[0]}" && -f "$LOG_DIR/flip_render.log" ]] && command -v gdb >/dev/null; then
                        "${_spark_env[@]}" gdb -nx -batch -ex run -ex 'bt 20' --args "${_spark_cmd[@]}" \
                            > "$LOG_DIR/flip_backtrace.log" 2>&1 || true
                        tail -n 25 "$LOG_DIR/flip_backtrace.log"
                    fi
                    stamp "FAIL: Lavapipe candidate render failed with FLINT_STRICT_GOLDEN=1 (refusing WARN+SKIP downgrade)"
                    exit 1
                fi
                stamp "WARN: Lavapipe candidate render unavailable (see build/ci-logs/flip_render*.log); leaving FLIP candidate unset"
                _flip_cand=""
            fi
        fi
    fi
    if [[ -n "$_flip_cand" && -f "$_flip_cand" && -f "$_flip_ref" ]]; then
        if [[ "$(realpath "$_flip_cand" 2>/dev/null || echo "$_flip_cand")" == "$(realpath "$_flip_ref" 2>/dev/null || echo "$_flip_ref")" ]]; then
            stamp "FAIL FLIP check: candidate and reference resolve to the same file (${_flip_ref})"
            exit 1
        fi
        stamp "Verifying Pure-Mojo FLIP candidate vs golden reference (qualify_graphics.sh)"
        if ! bash tools/qualify_graphics.sh --verify-pair \
            "$_flip_cand" "$_flip_ref" --flip-limit "${FLINT_FLIP_LIMIT:-0.02}" \
            --heatmap "$LOG_DIR/flip_failure_heatmap.png" \
            > "$LOG_DIR/flip_verify.log" 2>&1; then
            cat "$LOG_DIR/flip_verify.log"
            stamp "FAIL Pure-Mojo FLIP check"
            exit 1
        fi
        tail -n 1 "$LOG_DIR/flip_verify.log"
    else
        stamp "SKIP FLIP visual diff: no rendered candidate frame provided (set FLINT_PR_FLIP_CANDIDATE=<cand.png>; refusing self-referential golden compare)"
    fi

    # Always run v6 CLI/CI/template smoke tests in PR-fast mode
    if [[ -f "${ROOT}/tools/test_flint_v6_cli_ci.py" ]]; then
        stamp "Running CLI/DX/template/publish verification (test_flint_v6_cli_ci.py)"
        if ! python3 tools/test_flint_v6_cli_ci.py > "$LOG_DIR/v6_cli_ci.log" 2>&1; then
            cat "$LOG_DIR/v6_cli_ci.log"
            stamp "FAIL test_flint_v6_cli_ci.py"
            exit 1
        fi
        tail -n 3 "$LOG_DIR/v6_cli_ci.log"
    fi

    # Run EngineBenchSuite / perf_history gate on impacted labs + gate_verify.mojo check
    # Includes `render` under Lavapipe when headless so render-only PRs never pass with checked==0.
    mapfile -t _plan_labs < <(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("\n".join(d.get("impacted_labs", [])))')
    _plan_perf="$(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("1" if d.get("run_perf_gate") else "0")')"
    _ran_labs=()
    if [[ "$_plan_perf" == "1" && "${#_plan_labs[@]}" -gt 0 ]]; then
        _lab_lvp=""
        for _c in "${LVP_ICD_CANDIDATES[@]}"; do [[ -f "$_c" ]] && { _lab_lvp="$_c"; break; }; done
        _lab_jobs="${FLINT_CI_JOBS:-$jobs}"
        [[ "$_lab_jobs" =~ ^[0-9]+$ && "$_lab_jobs" -ge 1 ]] || _lab_jobs=1
        _labs_to_run=()
        for _lab in "${_plan_labs[@]}"; do
            [[ "$_lab" == "bench" ]] && continue
            _labs_to_run+=("$_lab")
        done
        if [[ "${#_labs_to_run[@]}" -gt 0 ]]; then
            # Use the same optimization level as the full gate. Finish all builds
            # before timing any lab so compilers don't compete with the samples.
            stamp "Building impacted labs (-O3, ${_lab_jobs} jobs): ${_labs_to_run[*]}"
            mkdir -p "${ROOT}/build/labs"
            _lab_pids=()
            _lab_active=0
            for _lab in "${_labs_to_run[@]}"; do
                rm -f "${ROOT}/build/labs/lab_${_lab}_perf.csv"
                bash tools/flint.sh compile-one "${ROOT}/labs/lab_${_lab}.mojo" \
                    "${ROOT}/build/labs/flint-lab-${_lab}" -O3 > "$LOG_DIR/lab_${_lab}.log" 2>&1 &
                _lab_pids+=("$!")
                _lab_active=$(( _lab_active + 1 ))
                if (( _lab_active >= _lab_jobs )); then
                    wait -n || true
                    _lab_active=$(( _lab_active - 1 ))
                fi
            done
            _lab_fail=0
            for _idx in "${!_lab_pids[@]}"; do
                _lpid="${_lab_pids[$_idx]}"
                _lname="${_labs_to_run[$_idx]}"
                if ! wait "$_lpid"; then
                    tail -n 30 "$LOG_DIR/lab_${_lname}.log" || true
                    stamp "FAIL build lab_${_lname}"
                    _lab_fail=1
                fi
            done
            if (( _lab_fail != 0 )); then
                exit 1
            fi
            for _lname in "${_labs_to_run[@]}"; do
                stamp "Measuring lab_${_lname}"
                _lab_cmd=(bash tools/flint.sh lab "$_lname")
                if [[ "$_lname" == "render" ]]; then
                    _lab_env=(env -u WAYLAND_DISPLAY -u DISPLAY FLINT_HEADLESS=1)
                    if [[ -n "$_lab_lvp" ]]; then
                        _lab_env+=(VK_ICD_FILENAMES="$_lab_lvp" VK_DRIVER_FILES="$_lab_lvp")
                    fi
                    _lab_cmd=("${_lab_env[@]}" "${_lab_cmd[@]}")
                fi
                if ! "${_lab_cmd[@]}" >> "$LOG_DIR/lab_${_lname}.log" 2>&1; then
                    tail -n 30 "$LOG_DIR/lab_${_lname}.log" || true
                    stamp "FAIL lab_${_lname}"
                    _lab_fail=1
                else
                    _ran_labs+=("$_lname")
                fi
            done
            if (( _lab_fail != 0 )); then
                exit 1
            fi
        fi
    fi
    if [[ "$_plan_perf" == "1" && -f "${ROOT}/tools/gate_verify.mojo" && -f "${ROOT}/docs/PERF_HISTORY.csv" ]]; then
        stamp "Building & verifying tools/gate_verify.mojo (--Werror, perf_history check)"
        _gv_bin="${ROOT}/build/gate_verify"
        if ! bash "${ROOT}/tools/flint.sh" compile-one "${ROOT}/tools/gate_verify.mojo" "$_gv_bin" "-O1" "" > "$LOG_DIR/gate_verify_build.log" 2>&1; then
            cat "$LOG_DIR/gate_verify_build.log"
            stamp "FAIL build tools/gate_verify.mojo"
            exit 1
        fi
        if [[ -f "${ROOT}/build/shots/open_world_noon_vista.png" \
            && -f "${ROOT}/build/shots/open_world_golden_citadel.png" \
            && -f "${ROOT}/build/shots/open_world_night_ltc_bokeh.png" \
            && -f "${ROOT}/build/shots/flint_studio.png" \
            && -f "${ROOT}/build/shots/flint_studio_smoke.png" \
            && ( -f "${ROOT}/build/shots/pr_fast_spark.png" || -f "${ROOT}/build/shots/flint_spark.png" ) ]]; then
            _gv_spark="${ROOT}/build/shots/pr_fast_spark.png"
            [[ -f "$_gv_spark" ]] || _gv_spark="${ROOT}/build/shots/flint_spark.png"
            [[ -f "${ROOT}/build/shots/flint_spark.png" ]] || cp "$_gv_spark" "${ROOT}/build/shots/flint_spark.png"
            if ! FLINT_GATE_NO_RERUN=1 "$_gv_bin" --no-rerun > "$LOG_DIR/gate_verify.log" 2>&1; then
                tail -n 30 "$LOG_DIR/gate_verify.log"
                stamp "FAIL gate_verify.mojo"
                exit 1
            fi
            tail -n 3 "$LOG_DIR/gate_verify.log"
        elif [[ "${#_ran_labs[@]}" -gt 0 ]]; then
            _plan_labs_csv="$(IFS=,; echo "${_ran_labs[*]}")"
            _head_commit="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)"
            stamp "Enforcing Pure-Mojo perf_history gate via gate_verify.mojo --perf-only --impacted-labs ${_plan_labs_csv} (fail-closed on checked==0)"
            if ! FLINT_GATE_NO_RERUN=1 FLINT_EXPECTED_COMMIT="$_head_commit" FLINT_IMPACTED_LABS="$_plan_labs_csv" \
                "$_gv_bin" --perf-only --impacted-labs "$_plan_labs_csv" --no-rerun > "$LOG_DIR/gate_verify.log" 2>&1; then
                tail -n 30 "$LOG_DIR/gate_verify.log"
                stamp "FAIL gate_verify.mojo --perf-only --impacted-labs ${_plan_labs_csv}"
                exit 1
            fi
            tail -n 3 "$LOG_DIR/gate_verify.log"
        elif [[ "${#_plan_labs[@]}" -gt 0 ]]; then
            stamp "FAIL: impacted labs (${_plan_labs[*]}) produced 0 runnable perf CSVs (refusing checked==0 silent pass)"
            exit 1
        else
            stamp "gate_verify.mojo compiled cleanly (no impacted labs scheduled in ci-plan)"
        fi
    fi

    # Optional live-MCP smoke check on Lavapipe when Studio/devtools changed or FLINT_CI_LIVE_MCP=1
    _plan_mcp="$(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("1" if d.get("run_live_mcp") else "0")')"
    if [[ "${FLINT_CI_LIVE_MCP:-0}" == "1" || "$_plan_mcp" == "1" ]]; then
        stamp "Building build/flint-studio for live-MCP smoke check"
        if ! bash "${ROOT}/tools/flint.sh" build studio > "$LOG_DIR/build_flint_studio.log" 2>&1; then
            tail -n 40 "$LOG_DIR/build_flint_studio.log"
            stamp "FAIL build flint-studio for live-MCP smoke check"
            exit 1
        fi
        if [[ ! -x "${ROOT}/build/flint-studio" ]]; then
            stamp "FAIL live-MCP smoke check: build/flint-studio missing after build"
            exit 1
        fi
        _mcp_lvp=""
        for _c in "${LVP_ICD_CANDIDATES[@]}"; do [[ -f "$_c" ]] && { _mcp_lvp="$_c"; break; }; done
        stamp "Running live-MCP Studio benchmark smoke check (flint_bench.py --mode live-mcp)"
        if ! env -u WAYLAND_DISPLAY -u DISPLAY VK_ICD_FILENAMES="$_mcp_lvp" VK_DRIVER_FILES="$_mcp_lvp" FLINT_HEADLESS=1 \
            python3 tools/flint_bench.py --mode live-mcp --studio-cmd "${ROOT}/build/flint-studio --mcp-stdio" \
            > "$LOG_DIR/live_mcp.log" 2>&1; then
            tail -n 30 "$LOG_DIR/live_mcp.log"
            stamp "FAIL live-MCP smoke check"
            exit 1
        fi
        tail -n 3 "$LOG_DIR/live_mcp.log"
    fi

    # Restrict suite execution to the impacted tokens when not a full rebuild (including core & studio suites!)
    _full_rb="$(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("1" if d.get("full_rebuild") else "0")')"
    _plan_cad_v6="$(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("1" if d.get("run_cad_v6") else "0")')"
    _has_imp_studio="$(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("1" if d.get("impacted_studio_suites") else "0")')"
    if [[ "$_full_rb" == "0" ]]; then
        _impact_tokens="$(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); toks=d.get("ci_suite_tokens", []); print(" ".join(toks))')"
        if [[ -z "$_impact_tokens" ]]; then
            stamp "No Mojo test suites impacted beyond v6 unit suite; running v6_build_dx_ci only"
            FLINT_CI_SUITES="v6_build_dx_ci"
        else
            FLINT_CI_SUITES="${_impact_tokens} v6_build_dx_ci"
        fi
        if [[ "$_has_imp_studio" == "1" ]]; then
            studio=1
        else
            studio=0
        fi
        stamp "PR-fast impacted FLINT_CI_SUITES=${FLINT_CI_SUITES} (studio=${studio})"
    fi
fi

# ---------------------------------------------------------------------------
# 2. --Werror builds. `flint.sh build` writes the build stamp, skips up-to-date binaries and uses the
#    gate's flags (-I src -I tests -O3 --fp-mode contract=off --Werror). Each group uses the requested compile budget
#    and finishes before the next starts, including on memory-constrained hosted runners.
# ---------------------------------------------------------------------------
build_fail=0
if [[ "$pr_fast" -eq 1 && "${_full_rb:-0}" == "0" ]]; then
    stamp "Building impacted PR-fast core, v5 & studio suites in parallel (--Werror, ${jobs} jobs)"
    (
        FLINT_LIB_ONLY=1 source "${ROOT}/tools/flint.sh"
        resolve_mojo
        mkdir -p "${ROOT}/build/v5" "${ROOT}/build/studio-tests"
        declare -A _seen_targets=()
        _pr_targets=()
        _enqueue_target() {
            local src="$1" out="$2" opt="${3:--O3}" label="$4"
            [[ -f "$src" ]] || return 0
            [[ -n "${_seen_targets[$out]:-}" ]] && return 0
            _seen_targets["$out"]=1
            _pr_targets+=("${src}|${out}|${opt}|${label}")
        }
        _enqueue_target "${ROOT}/tests/test_flint_v6_build_dx_ci.mojo" "${ROOT}/build/flint-v6-build-dx-ci-test" "-O3" "v6_build_dx_ci"
        if [[ "${_plan_cad_v6:-0}" == "1" ]]; then
            _enqueue_target "${ROOT}/tools/cad_v6_tool.mojo" "${ROOT}/build/flint-cad-v6" "-O3" "cad_v6_cli"
        fi
        mapfile -t _imp_core < <(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("\n".join(d.get("impacted_core_suites", [])))')
        for _c in "${_imp_core[@]}"; do
            [[ -n "$_c" && -f "${ROOT}/tests/${_c}.mojo" ]] || continue
            case "$_c" in
                test_flint) _enqueue_target "${ROOT}/tests/test_flint.mojo" "${ROOT}/build/flint-test" "-O3" "unit_vulkan" ;;
                test_e2e) _enqueue_target "${ROOT}/tests/test_e2e.mojo" "${ROOT}/build/flint-e2e" "-O3" "e2e" ;;
                test_embedded_ide) _enqueue_target "${ROOT}/tests/test_embedded_ide.mojo" "${ROOT}/build/flint-embedded-ide-test" "-O3" "embedded_ide" ;;
                test_hygiene_and_cooker) _enqueue_target "${ROOT}/tests/test_hygiene_and_cooker.mojo" "${ROOT}/build/flint-hygiene-cooker-test" "-O3" "hygiene_cooker" ;;
                test_cycles) _enqueue_target "${ROOT}/tests/test_cycles.mojo" "${ROOT}/build/flint-cycles-test" "-O3" "cycles" ;;
                test_flint_v6_build_dx_ci) _enqueue_target "${ROOT}/tests/test_flint_v6_build_dx_ci.mojo" "${ROOT}/build/flint-v6-build-dx-ci-test" "-O3" "v6_build_dx_ci" ;;
                test_flint_v11g_studio_hardening) _enqueue_target "${ROOT}/tests/test_flint_v11g_studio_hardening.mojo" "${ROOT}/build/flint-v11g-studio-hardening-test" "-O1" "test_flint_v11g_studio_hardening" ;;
                test_flint_v11g_media_and_ui) _enqueue_target "${ROOT}/tests/test_flint_v11g_media_and_ui.mojo" "${ROOT}/build/flint-v11g-media-and-ui-test" "-O1" "test_flint_v11g_media_and_ui" ;;
                test_flint_v6_*)
                    _kebab="${_c#test_flint_}"
                    _kebab="${_kebab//_/-}"
                    _enqueue_target "${ROOT}/tests/${_c}.mojo" "${ROOT}/build/flint-${_kebab}-test" "-O3" "${_c}"
                    ;;
                test_flint_v11g_*)
                    _kebab="${_c#test_flint_}"
                    _kebab="${_kebab//_/-}"
                    _enqueue_target "${ROOT}/tests/${_c}.mojo" "${ROOT}/build/flint-${_kebab}-test" "-O1" "${_c}"
                    ;;
                test_flint_v*_*) _enqueue_target "${ROOT}/tests/${_c}.mojo" "${ROOT}/build/v5/${_c}" "-O1" "${_c}" ;;
            esac
        done
        mapfile -t _imp_v5 < <(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("\n".join(d.get("impacted_v5_suites", [])))')
        for _s in "${_imp_v5[@]}"; do
            [[ -n "$_s" && -f "${ROOT}/tests/${_s}.mojo" ]] || continue
            [[ "$_s" == "test_flint_v6_build_dx_ci" ]] && continue
            _enqueue_target "${ROOT}/tests/${_s}.mojo" "${ROOT}/build/v5/${_s}" "-O3" "${_s}"
        done
        mapfile -t _imp_studio < <(python3 -c 'import json; d=json.load(open("build/ci-logs/ci_plan.json")); print("\n".join(d.get("impacted_studio_suites", [])))')
        for _st in "${_imp_studio[@]}"; do
            [[ -n "$_st" && -f "${ROOT}/tests/${_st}.mojo" ]] || continue
            _enqueue_target "${ROOT}/tests/${_st}.mojo" "${ROOT}/build/studio-tests/${_st}" "-O1" "${_st}"
        done
        _pr_build_jobs="${jobs}"
        [[ "$_pr_build_jobs" =~ ^[1-9][0-9]*$ ]] || _pr_build_jobs=1
        _pr_pids=()
        _pr_labels=()
        _pr_active=0
        for _spec in "${_pr_targets[@]}"; do
            IFS='|' read -r _src _out _opt _lbl <<<"$_spec"
            (
                compile_mojo "$_src" "$_out" "$_opt"
            ) > "$LOG_DIR/build_pr_${_lbl}.log" 2>&1 &
            _pr_pids+=("$!")
            _pr_labels+=("$_lbl")
            _pr_active=$(( _pr_active + 1 ))
            if (( _pr_active >= _pr_build_jobs )); then
                wait -n || true
                _pr_active=$(( _pr_active - 1 ))
            fi
        done
        _pr_rc=0
        for _i in "${!_pr_pids[@]}"; do
            if ! wait "${_pr_pids[$_i]}"; then
                echo "[CI] FAIL build ${_pr_labels[$_i]}:" >&2
                tail -n 30 "$LOG_DIR/build_pr_${_pr_labels[$_i]}.log" >&2 || true
                _pr_rc=1
            fi
        done
        exit "$_pr_rc"
    ) > "$LOG_DIR/build_pr_fast.log" 2>&1 || { build_fail=1; stamp "FAIL build pr-fast (see build/ci-logs/build_pr_fast.log)"; }
elif (( cpu_shard > 0 )); then
    mkdir -p build/v5
    for src in "${versioned_tests[@]}"; do
        base="${src##*/}"
        stamp "Building $base (--Werror, -O3)"
        bash tools/flint.sh compile-one "$ROOT/$src" "$ROOT/build/v5/${base%.mojo}" -O3 \
            >> "$LOG_DIR/build_v5.log" 2>&1 || { tail -n 30 "$LOG_DIR/build_v5.log"; exit 1; }
    done
elif [[ "$studio" -ne 2 ]]; then
    stamp "Building test binaries (--Werror, ${jobs} parallel v5 jobs)"
    if (( cpu_shard < 0 )); then
        bash tools/flint.sh build v5 -j "$jobs" > "$LOG_DIR/build_v5.log" 2>&1 || { build_fail=1; stamp "FAIL build v5 (see build/ci-logs/build_v5.log)"; }
    fi
    (
        bash tools/flint.sh build unit -j "$jobs" &&
        bash tools/flint.sh build e2e &&
        bash tools/flint.sh build cycles -j "$jobs" &&
        bash tools/flint.sh build sketch_host &&
        bash tools/flint.sh build sketch_01 &&
        {
            # All test_flint_v6_*.mojo and test_flint_v11g_*.mojo suites are already compiled ONCE
            # by `flint.sh build unit` above into `build/flint-<kebab>-test` (no redundant -O1 rebuild).
            # Compile only any future non-v5/non-unit `test_flint_v*_*.mojo` missing a unit binary.
            mkdir -p "${ROOT}/build/v5"
            for _vsrc in "${ROOT}"/tests/test_flint_v*_*.mojo; do
                [[ -f "$_vsrc" ]] || continue
                _vbase="$(basename "$_vsrc" .mojo)"
                [[ "$_vbase" == test_flint_v5_* ]] && continue
                _vkebab="${_vbase#test_flint_}"
                _vkebab="${_vkebab//_/-}"
                if [[ -x "${ROOT}/build/flint-${_vkebab}-test" ]]; then
                    continue
                fi
                bash tools/flint.sh compile-one "$_vsrc" "${ROOT}/build/v5/${_vbase}" "-O1" "" || exit 1
            done
        }
    ) > "$LOG_DIR/build_core.log" 2>&1 || { build_fail=1; stamp "FAIL build unit/e2e/cycles (see build/ci-logs/build_core.log)"; }
fi
if [[ "$studio" -ne 0 && ! ( "$pr_fast" -eq 1 && "${_full_rb:-0}" == "0" ) ]]; then
    # Each Studio suite imports the whole editor; -O1 keeps them to a few minutes each.
    stamp "Building Studio suites (--Werror, -O1)"
    FLINT_STUDIO_TEST_OPT=-O1 bash tools/flint.sh test studio --build-only > "$LOG_DIR/build_studio.log" 2>&1 || { build_fail=1; stamp "FAIL build studio (see build/ci-logs/build_studio.log)"; }
fi
if [[ "$build_fail" -ne 0 ]]; then
    grep -hE 'error|warning' "$LOG_DIR"/build_*.log | head -n 60
    exit 1
fi
stamp "Build OK"
[[ "$build_only" -eq 1 ]] && { stamp "PASS (build only)"; exit 0; }

# ---------------------------------------------------------------------------
# 2b. Flint v6 CAD CLI (`build/flint-cad-v6 info`) + CAD MCP (`--self-test`) gate
# ---------------------------------------------------------------------------
_run_cad_v6_gate=0
if [[ "$studio" -ne 2 ]]; then
    if [[ "$pr_fast" -eq 0 || "${_full_rb:-0}" == "1" || "${_plan_cad_v6:-0}" == "1" ]]; then
        _run_cad_v6_gate=1
    fi
fi
if [[ "$_run_cad_v6_gate" -eq 1 ]]; then
    if [[ ! -x "${ROOT}/build/flint-cad-v6" && -f "${ROOT}/tools/cad_v6_tool.mojo" ]]; then
        stamp "Building build/flint-cad-v6 for CAD v6 CLI smoke check"
        if ! bash "${ROOT}/tools/flint.sh" compile-one "${ROOT}/tools/cad_v6_tool.mojo" "${ROOT}/build/flint-cad-v6" "-O3" "" > "$LOG_DIR/build_cad_v6_cli.log" 2>&1; then
            tail -n 40 "$LOG_DIR/build_cad_v6_cli.log" || true
            stamp "FAIL build build/flint-cad-v6"
            exit 1
        fi
    fi
    if [[ -x "${ROOT}/build/flint-cad-v6" ]]; then
        stamp "Smoke-checking Flint v6 Native CAD CLI (build/flint-cad-v6 info)"
        if ! "${ROOT}/build/flint-cad-v6" info > "$LOG_DIR/cad_v6_info.log" 2>&1 || ! grep -q '"ok": true' "$LOG_DIR/cad_v6_info.log"; then
            cat "$LOG_DIR/cad_v6_info.log" || true
            stamp "FAIL build/flint-cad-v6 info smoke check"
            exit 1
        fi
        tail -n 1 "$LOG_DIR/cad_v6_info.log"
    fi
    if [[ -f "${ROOT}/tools/flint_cad_mcp.py" ]]; then
        stamp "Running Flint v6 CAD MCP Server self-test (python3 tools/flint_cad_mcp.py --self-test)"
        if ! python3 "${ROOT}/tools/flint_cad_mcp.py" --self-test > "$LOG_DIR/cad_v6_mcp.log" 2>&1; then
            tail -n 40 "$LOG_DIR/cad_v6_mcp.log" || true
            stamp "FAIL tools/flint_cad_mcp.py --self-test"
            exit 1
        fi
        tail -n 2 "$LOG_DIR/cad_v6_mcp.log"
    fi
fi

# ---------------------------------------------------------------------------
# 3. Run CPU-safe suites in parallel.
# ---------------------------------------------------------------------------
cpu_env=()
if [[ "${FLINT_CI_HIDE_GPU:-1}" != "0" ]]; then
    # No Vulkan ICD and no display: what a GPU-less runner sees. (The MAX GPU is left visible:
    # hiding it with CUDA_VISIBLE_DEVICES= makes MAX's DeviceContext segfault instead of raising.)
    cpu_env=(env -u WAYLAND_DISPLAY -u DISPLAY VK_ICD_FILENAMES=/nonexistent/none.json
             VK_DRIVER_FILES=/nonexistent/none.json FLINT_HEADLESS=1)
fi
lvp_icd=""
if [[ "${FLINT_CI_VULKAN:-1}" != "0" ]]; then
    for c in "${LVP_ICD_CANDIDATES[@]}"; do [[ -f "$c" ]] && { lvp_icd="$c"; break; }; done
fi
vk_env=(env -u WAYLAND_DISPLAY -u DISPLAY VK_ICD_FILENAMES="$lvp_icd" VK_DRIVER_FILES="$lvp_icd" FLINT_HEADLESS=1)

# The Studio suites' async gameplay builds spawn the Mojo compiler; hand them the pixi toolchain
# (a missing compiler must fail those tests, not pass as a "failed build").
pixi_prefix="${ROOT}/.pixi/envs/default"
if [[ -x "${pixi_prefix}/bin/mojo" ]]; then
    export FLINT_MOJO_BIN="${FLINT_MOJO_BIN:-${pixi_prefix}/bin/mojo}"
    export MOJO_PREFIX="${MOJO_PREFIX:-${pixi_prefix}}"
    export PATH="${pixi_prefix}/bin:${PATH}"
    export MODULAR_HOME="${MODULAR_HOME:-${pixi_prefix}/share/max}"
    export LD_LIBRARY_PATH="${pixi_prefix}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

all_suites=()
if [[ "$studio" -ne 2 ]]; then
    all_suites+=("${CPU_SUITES[@]}")
    for src in "${versioned_tests[@]}"; do
        base="$(basename "$src" .mojo)"
        [[ "$base" == "test_flint_v6_build_dx_ci" ]] && continue
        [[ " ${V5_EXCLUDE[*]-} " == *" ${base} "* ]] && continue
        if [[ "$base" == test_flint_v5_* ]]; then
            all_suites+=("${base#test_flint_}  build/v5/${base}")
        else
            _kebab="${base#test_flint_}"
            _kebab="${_kebab//_/-}"
            if [[ -x "${ROOT}/build/flint-${_kebab}-test" || "$base" == test_flint_v6_* || "$base" == test_flint_v11g_* ]]; then
                all_suites+=("${base#test_flint_}  build/flint-${_kebab}-test")
            else
                all_suites+=("${base#test_flint_}  build/v5/${base}")
            fi
        fi
    done
fi
if [[ "$studio" -ne 0 ]]; then
    all_suites+=("${STUDIO_SUITES[@]}")
fi
if [[ "$studio" -eq 2 || "$cpu_shard" -gt 0 ]]; then
    :
elif [[ -n "$lvp_icd" ]]; then
    for e in "${VULKAN_SUITES[@]}"; do all_suites+=("$e"); done
    stamp "Vulkan suites use lavapipe: ${lvp_icd}"
else
    vk_names=()
    for e in "${VULKAN_SUITES[@]}"; do read -r n _ <<<"$e"; vk_names+=("$n"); done
    stamp "No lavapipe ICD (or FLINT_CI_VULKAN=0): build-only ${vk_names[*]}"
fi

selected=()
for entry in "${all_suites[@]}"; do
    read -r name bin <<<"$entry"
    if [[ -n "${FLINT_CI_SUITES:-}" && " ${FLINT_CI_SUITES} " != *" ${name} "* ]]; then
        continue
    fi
    selected+=("$name $bin")
done

run_jobs="${FLINT_CI_RUN_JOBS:-$(nproc 2>/dev/null || echo 4)}"
if [[ ! "$run_jobs" =~ ^[1-9][0-9]*$ ]]; then
    run_jobs=4
fi
stamp "Running ${#selected[@]} suites (max ${run_jobs} concurrent)"

_have_wait_p=0
if (( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) )); then
    _have_wait_p=1
fi

declare -A pid_to_name=()
active_pids=()
passed=()
failed=()

_record_suite_result() {
    local rname="$1"
    local rrc="$2"
    if [[ "$rrc" -eq 0 ]]; then
        passed+=("$rname")
        stamp "PASS ${rname} ($(tail -n 1 "$LOG_DIR/${rname}.log" | sed 's/.*seconds=//')s)"
    else
        failed+=("$rname")
        stamp "FAIL ${rname} ($(tail -n 1 "$LOG_DIR/${rname}.log"))"
        tail -n 25 "$LOG_DIR/${rname}.log" | sed "s/^/    [${rname}] /"
        fail=1
    fi
}

_reap_one() {
    if [[ "$_have_wait_p" -eq 1 ]]; then
        local done_pid="" rc=0
        if wait -n -p done_pid; then
            rc=0
        else
            rc=$?
        fi
        if [[ -n "$done_pid" && -n "${pid_to_name[$done_pid]:-}" ]]; then
            local rname="${pid_to_name[$done_pid]}"
            unset 'pid_to_name[$done_pid]'
            local next_active=() p
            for p in "${active_pids[@]}"; do
                [[ "$p" == "$done_pid" ]] || next_active+=("$p")
            done
            active_pids=("${next_active[@]}")
            _record_suite_result "$rname" "$rc"
            return 0
        fi
    fi
    # Fallback for Bash < 5.1: wait for the oldest active PID.
    local oldest="${active_pids[0]}"
    local rname="${pid_to_name[$oldest]}"
    unset 'pid_to_name[$oldest]'
    active_pids=("${active_pids[@]:1}")
    local rc=0
    if wait "$oldest"; then
        rc=0
    else
        rc=$?
    fi
    _record_suite_result "$rname" "$rc"
}

for entry in "${selected[@]}"; do
    while [[ "${#active_pids[@]}" -ge "$run_jobs" ]]; do
        _reap_one
    done
    read -r name bin <<<"$entry"
    (
        state_dir="$(mktemp -d "${TMPDIR:-/tmp}/flint-ci-state.XXXXXX")"
        s0=$SECONDS
        runner=("${cpu_env[@]}")
        [[ " ${VULKAN_SUITES[*]} " == *" ${bin} "* ]] && runner=("${vk_env[@]}")
        [[ "$bin" == *.sh ]] && runner+=(bash)
        XDG_STATE_HOME="$state_dir" "${runner[@]}" "${ROOT}/${bin}" > "$LOG_DIR/${name}.log" 2>&1
        rc=$?
        rm -rf "$state_dir"
        echo "rc=${rc} seconds=$(( SECONDS - s0 ))" >> "$LOG_DIR/${name}.log"
        exit "$rc"
    ) &
    _pid=$!
    pid_to_name["$_pid"]="$name"
    active_pids+=("$_pid")
done

while [[ "${#active_pids[@]}" -gt 0 ]]; do
    _reap_one
done

echo "------------------------------------------------------------"
stamp "${#passed[@]} passed, ${#failed[@]} failed (logs: build/ci-logs/)"
if [[ "$fail" -ne 0 ]]; then
    stamp "FAILED: ${failed[*]}"
    exit 1
fi
stamp "PASS"
