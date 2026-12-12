#!/usr/bin/env bash
# R7 Tier 1 & Tier 2 E2E Suite: Repository, Standalone, Orphan & Gate Compliance

_r7_t1_flint_sh_check_orphans() {
    (cd "$ROOT" && bash "${ROOT}/tools/flint.sh" test --check-orphans >/dev/null)
}

_r7_t1_flint_cli_check_orphans_json() {
    local json_out
    json_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" --check-orphans --json)" || return 1
    python3 - "$json_out" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
assert doc.get("ok") is True, doc
assert doc.get("top_level_orphans") == [], doc
assert doc.get("e2e_orphans") == [], doc
assert doc.get("non_executable_scripts") == [], doc
PY
}

_r7_t1_sync_verify() {
    (cd "$ROOT" && bash "${ROOT}/tools/sync_from_deepsong.sh" --verify >/dev/null)
}

_r7_t1_git_build_clean() {
    local ls_tracked status_tracked
    ls_tracked="$(git -C "$ROOT" ls-files build/)" || return 1
    if [[ -n "$ls_tracked" ]]; then
        echo "Tracked files found under build/: $ls_tracked" >&2
        return 1
    fi
    status_tracked="$(git -C "$ROOT" status --porcelain build/)" || return 1
    if [[ -n "$status_tracked" ]]; then
        echo "Staged/dirty files found under build/: $status_tracked" >&2
        return 1
    fi
    return 0
}

_r7_t1_cli_list_e2e_opaque() {
    local list_out
    list_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" --list --suite e2e_opaque --tier all)" || return 1
    local f
    for f in \
        test_r1_r7_t1_smoke.sh \
        test_r1_r7_t2_boundary.sh \
        test_r1_r7_t3_cross_feature.sh \
        test_r1_r7_t4_workflows.sh; do
        if ! echo "$list_out" | grep -q "$f"; then
            echo "Missing $f in --list output" >&2
            return 1
        fi
        if echo "$list_out" | grep "$f" | grep -q "NOT EXECUTABLE"; then
            echo "$f listed as NOT EXECUTABLE" >&2
            return 1
        fi
    done
    return 0
}

_r7_t2_wrappers_executable() {
    local f
    for f in \
        "${ROOT}/tests/e2e_opaque/test_r1_r7_t1_smoke.sh" \
        "${ROOT}/tests/e2e_opaque/test_r1_r7_t2_boundary.sh" \
        "${ROOT}/tests/e2e_opaque/test_r1_r7_t3_cross_feature.sh" \
        "${ROOT}/tests/e2e_opaque/test_r1_r7_t4_workflows.sh" \
        "${ROOT}/tests/e2e_opaque/r1_r7_suite/run_r1_r7.sh"; do
        [[ -x "$f" ]] || { echo "Not executable: $f" >&2; return 1; }
    done
    return 0
}

_r7_t2_zero_stray_files() {
    local p name
    for p in "${ROOT}/tests/e2e_opaque"/*; do
        [[ -f "$p" ]] || continue
        name="$(basename "$p")"
        if [[ "$name" == "run_e2e_opaque.sh" ]]; then
            continue
        fi
        if [[ "$name" == test_*.mojo || "$name" == test_*.sh ]]; then
            continue
        fi
        echo "Stray top-level file in tests/e2e_opaque/: $name" >&2
        return 1
    done
    return 0
}

_r7_t2_zero_game_imports() {
    python3 - "${ROOT}/src/flint" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
pat = re.compile(r"^\s*(?:from|import)\s+(?:gameplay|world)\b")
bad = []
for p in sorted(root.rglob("*.mojo")):
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if pat.match(line):
            bad.append(f"{p}:{i}: {line}")
assert not bad, "Game module leaks in src/flint/: " + "; ".join(bad)
PY
}

_r7_t2_zero_top_level_orphans() {
    local json_out
    json_out="$(cd "$ROOT" && python3 "${ROOT}/tools/flint_cli.py" --check-orphans --json)" || return 1
    python3 - "$json_out" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
assert doc.get("top_level_orphans") == [], doc.get("top_level_orphans")
PY
}

_r7_t2_suite_shell_syntax() {
    local f
    for f in "${ROOT}/tests/e2e_opaque"/test_r1_r7_*.sh "${ROOT}/tests/e2e_opaque/r1_r7_suite"/*.sh; do
        [[ -f "$f" ]] || continue
        bash -n "$f" || return 1
    done
    return 0
}

run_tier_r7_tests() {
    local tier="$1"
    if [[ "$tier" == "1" ]]; then
        r1_r7_run_case "r7_t1_flint_sh_check_orphans" "bash tools/flint.sh test --check-orphans exits 0" _r7_t1_flint_sh_check_orphans
        r1_r7_run_case "r7_t1_flint_cli_check_orphans_json" "python3 tools/flint_cli.py --check-orphans --json passes cleanly" _r7_t1_flint_cli_check_orphans_json
        r1_r7_run_case "r7_t1_sync_from_deepsong_verify" "bash tools/sync_from_deepsong.sh --verify exits 0" _r7_t1_sync_verify
        r1_r7_run_case "r7_t1_git_build_clean" "git status --porcelain build/ is empty" _r7_t1_git_build_clean
        r1_r7_run_case "r7_t1_cli_list_e2e_opaque_r1_r7" "flint_cli.py --list --suite e2e_opaque --tier all lists R1-R7 tiers" _r7_t1_cli_list_e2e_opaque
    elif [[ "$tier" == "2" ]]; then
        r1_r7_run_case "r7_t2_wrappers_executable" "All 4 top-level R1-R7 tier wrappers and run_r1_r7.sh are executable" _r7_t2_wrappers_executable
        r1_r7_run_case "r7_t2_zero_stray_files_in_e2e_opaque" "Zero stray non-test files directly in tests/e2e_opaque/" _r7_t2_zero_stray_files
        r1_r7_run_case "r7_t2_zero_game_imports_in_src_flint" "Zero gameplay.*/world.* imports in src/flint/" _r7_t2_zero_game_imports
        r1_r7_run_case "r7_t2_zero_top_level_test_orphans" "Zero top-level tests/test_*.mojo orphans" _r7_t2_zero_top_level_orphans
        r1_r7_run_case "r7_t2_suite_shell_syntax" "bash -n passes on all R1-R7 suite shell scripts" _r7_t2_suite_shell_syntax
    fi
}
