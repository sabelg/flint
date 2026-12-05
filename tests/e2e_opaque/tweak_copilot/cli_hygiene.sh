#!/usr/bin/env bash
# CLI & Repo Hygiene 4-Tier Opaque-Box E2E Suite (F2, F3 CLI, F11, F12, F13, F14).
# Sourced or executed by tests/e2e_opaque/test_tweak_copilot_e2e.sh.

_cli_resolve_emberwell_bin() {
    local out_var="$1"
    local prebuilt="${ROOT}/build/flint-emberwell"
    local src="${ROOT}/examples/emberwell/main.mojo"
    if [[ -x "$prebuilt" && -f "$src" && ! "$src" -nt "$prebuilt" ]]; then
        printf -v "$out_var" '%s' "$prebuilt"
        return 0
    fi
    local cached="${TMPD}/bin/flint-emberwell"
    if [[ -x "$cached" ]]; then
        printf -v "$out_var" '%s' "$cached"
        return 0
    fi
    if compile_mojo_harness "$src" "$cached" "$OPT" "${TMPD}/compile_emberwell.log"; then
        printf -v "$out_var" '%s' "$cached"
        return 0
    fi
    return 1
}

_cli_run_preview_headless() {
    local target="$1"
    local out_png="$2"
    local log_file="$3"
    local max_wait="${4:-480}"
    rm -f "$out_png"
    FLINT_WINDOWED=0 FLINT_HEADLESS=1 DISPLAY="" WAYLAND_DISPLAY="" \
        bash "${ROOT}/tools/flint.sh" preview "$target" -- --headless-smoke --out "$out_png" >"$log_file" 2>&1 &
    local p_pid=$!
    local waited=0
    local found=0
    while [[ $waited -lt $max_wait ]]; do
        if [[ -s "$out_png" ]]; then
            # Wait briefly for writer to finish flushing
            sleep 0.3
            found=1
            break
        fi
        if ! kill -0 "$p_pid" 2>/dev/null; then
            break
        fi
        sleep 0.5
        waited=$((waited + 1))
    done
    kill -TERM "$p_pid" 2>/dev/null || true
    local term_wait=0
    while kill -0 "$p_pid" 2>/dev/null && [[ $term_wait -lt 30 ]]; do
        sleep 0.1
        term_wait=$((term_wait + 1))
    done
    if kill -0 "$p_pid" 2>/dev/null; then
        kill -KILL "$p_pid" 2>/dev/null || true
    fi
    wait "$p_pid" 2>/dev/null || true
    [[ "$found" -eq 1 && -s "$out_png" ]]
}

# ============================================================================
# TIER 1: HAPPY-PATH CLI & HYGIENE (20 tests: F2 x5, F11 x5, F12 x5, F13 x5)
# ============================================================================

# --- F2 Tier 1 (5 tests) ---
t1_f2_scaffold_succeeds_and_imports_tweaks() {
    local id="t1_f2_scaffold_succeeds_and_imports_tweaks"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_g1"
    local rc=0
    bash "${ROOT}/tools/flint.sh" new "$gdir" >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        fail_test "$id" "flint.sh new exited $rc"
        return
    fi
    local f
    for f in flint.toml assets/main.flscn pixi.toml .gitignore README.md tools/run.sh src/main.mojo src/gameplay.mojo; do
        if [[ ! -e "${gdir}/${f}" ]]; then
            fail_test "$id" "missing scaffold file $f"
            return
        fi
    done
    if grep -q "TweakPanel" "${gdir}/src/main.mojo" && grep -q "flint\.devtools\.tweaks" "${gdir}/src/main.mojo" \
        && grep -q "RenderPluginStateResource" "${gdir}/src/main.mojo" && grep -q "ui_draw_list" "${gdir}/src/main.mojo"; then
        pass_test "$id"
    else
        fail_test "$id" "scaffold src/main.mojo missing TweakPanel/UiDrawList wiring"
    fi
}

t1_f2_scaffold_compiles_strict_werror() {
    local id="t1_f2_scaffold_compiles_strict_werror"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_g1"
    if [[ ! -d "$gdir" ]]; then
        bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || true
    fi
    local rc=0
    (
        cd "$gdir"
        FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --headless-smoke
    ) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -x "${gdir}/build/f2_g1" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "tools/run.sh --headless-smoke failed rc=${rc}"
    fi
}

t1_f2_scaffold_headless_smoke_zero_crash() {
    local id="t1_f2_scaffold_headless_smoke_zero_crash"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_g1"
    if [[ ! -x "${gdir}/build/f2_g1" ]]; then
        bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || true
        (cd "$gdir" && FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --headless-smoke) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || true
    fi
    if [[ -s "${TMPD}/t1_f2_scaffold_compiles_strict_werror.out" ]]; then
        cp -f "${TMPD}/t1_f2_scaffold_compiles_strict_werror.out" "${TMPD}/${id}.out"
    fi
    if grep -q "Headless v5 frame loop OK" "${TMPD}/${id}.out"; then
        pass_test "$id"
    else
        fail_test "$id" "missing Headless v5 frame loop OK in output"
    fi
}

t1_f2_scaffold_shots_png_valid() {
    local id="t1_f2_scaffold_shots_png_valid"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_g1"
    if [[ ! -d "$gdir" ]]; then
        bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || true
    fi
    local out_png="${TMPD}/f2_g1_shot.png"
    local rc=0
    (
        cd "$gdir"
        FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --shots --out "$out_png"
    ) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -s "$out_png" ]] && validate_png_dims "$out_png" 1280 720 2>>"${TMPD}/${id}.err"; then
        pass_test "$id"
    else
        fail_test "$id" "shots failed or invalid 1280x720 PNG (rc=${rc})"
    fi
}

t1_f2_scaffold_tweaks_wired_before_stage_last() {
    local id="t1_f2_scaffold_tweaks_wired_before_stage_last"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_g1"
    if [[ ! -f "${gdir}/src/main.mojo" ]]; then
        bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || true
    fi
    if grep -q "handle_input" "${gdir}/src/main.mojo" && grep -q "TweakPanel" "${gdir}/src/main.mojo" \
        && grep -qE "\.render\(|ui_draw_list" "${gdir}/src/main.mojo" \
        && grep -qE "STAGE_POST_UPDATE|STAGE_UPDATE|STAGE_LAST" "${gdir}/src/main.mojo"; then
        pass_test "$id"
    else
        fail_test "$id" "scaffold src/main.mojo missing handle_input/render/stage wiring"
    fi
}

# --- F11 Tier 1 (5 tests) ---
t1_f11_gitignore_contains_flint_dir() {
    local id="t1_f11_gitignore_contains_flint_dir"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    if grep -qxE '\.flint/?' "${ROOT}/.gitignore"; then
        pass_test "$id"
    else
        fail_test "$id" ".gitignore does not contain .flint/"
    fi
}

t1_f11_git_check_ignore_flint_root() {
    local id="t1_f11_git_check_ignore_flint_root"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    if git -C "$ROOT" check-ignore -q ".flint/"; then
        pass_test "$id"
    else
        fail_test "$id" "git check-ignore did not match .flint/"
    fi
}

t1_f11_git_check_ignore_recent_scenes_and_welcome() {
    local id="t1_f11_git_check_ignore_recent_scenes_and_welcome"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    if git -C "$ROOT" check-ignore -q ".flint/recent_scenes.txt" \
        && git -C "$ROOT" check-ignore -q ".flint/welcome_seen"; then
        pass_test "$id"
    else
        fail_test "$id" "git check-ignore failed for .flint/recent_scenes.txt or .flint/welcome_seen"
    fi
}

t1_f11_git_check_ignore_autosave_flscnb() {
    local id="t1_f11_git_check_ignore_autosave_flscnb"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    if git -C "$ROOT" check-ignore -q ".flint/autosave/scene-1234.autosave.flscnb"; then
        pass_test "$id"
    else
        fail_test "$id" "git check-ignore failed for .flint/autosave/*.autosave.flscnb"
    fi
}

t1_f11_git_status_no_untracked_flint() {
    local id="t1_f11_git_status_no_untracked_flint"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    if git -C "$ROOT" status --porcelain | grep -qE '^\?\? \.flint/?$'; then
        fail_test "$id" "git status reports untracked .flint/"
    else
        pass_test "$id"
    fi
}

# --- F12 Tier 1 (5 tests) ---
t1_f12_build_emberwell_succeeds() {
    local id="t1_f12_build_emberwell_succeeds"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local rc=0
    bash "${ROOT}/tools/flint.sh" build emberwell >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -x "${ROOT}/build/flint-emberwell" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "tools/flint.sh build emberwell failed rc=${rc}"
    fi
}

t1_f12_emberwell_headless_smoke_png_valid() {
    local id="t1_f12_emberwell_headless_smoke_png_valid"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local bin="${ROOT}/build/flint-emberwell"
    if [[ ! -x "$bin" ]]; then
        _cli_resolve_emberwell_bin bin || { fail_test "$id" "emberwell binary unavailable"; return; }
    fi
    local out_png="${TMPD}/ew_smoke.png"
    local rc=0
    (cd "$TMPD" && "$bin" --headless-smoke --out "$out_png") >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -s "$out_png" ]] && validate_png_dims "$out_png" 1280 720 2>>"${TMPD}/${id}.err"; then
        pass_test "$id"
    else
        fail_test "$id" "emberwell --headless-smoke failed rc=${rc}"
    fi
}

t1_f12_emberwell_shots_png_valid() {
    local id="t1_f12_emberwell_shots_png_valid"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local bin="${ROOT}/build/flint-emberwell"
    if [[ ! -x "$bin" ]]; then
        _cli_resolve_emberwell_bin bin || { fail_test "$id" "emberwell binary unavailable"; return; }
    fi
    local out_png="${TMPD}/ew_shots.png"
    local rc=0
    (cd "$TMPD" && "$bin" --shots --out "$out_png") >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -s "$out_png" ]] && grep -q "Wrote headless frame" "${TMPD}/${id}.out" \
        && validate_png_dims "$out_png" 1280 720 2>>"${TMPD}/${id}.err"; then
        pass_test "$id"
    else
        fail_test "$id" "emberwell --shots failed rc=${rc}"
    fi
}

t1_f12_preview_emberwell_resolves_and_runs_headless() {
    local id="t1_f12_preview_emberwell_resolves_and_runs_headless"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local out_png="${TMPD}/ew_preview.png"
    if _cli_run_preview_headless "emberwell" "$out_png" "${TMPD}/${id}.log" 480 \
        && validate_png_dims "$out_png" 1280 720 2>>"${TMPD}/${id}.log"; then
        pass_test "$id"
    else
        fail_test "$id" "tools/flint.sh preview emberwell did not emit valid PNG"
    fi
}

t1_f12_tools_flint_sh_wires_emberwell_build_all_and_gate() {
    local id="t1_f12_tools_flint_sh_wires_emberwell_build_all_and_gate"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local sh="${ROOT}/tools/flint.sh"
    local ok=1
    awk '/^cmd_build\(\)/,/^}/ { if (/emberwell/) found=1 } END { exit !found }' "$sh" || ok=0
    awk '/^preview_source\(\)/,/^}/ { if (/emberwell/) found=1 } END { exit !found }' "$sh" || ok=0
    awk '/^cmd_gate\(\)/,/^}/ { if (/emberwell/) found=1 } END { exit !found }' "$sh" || ok=0
    if [[ "$ok" -eq 1 ]]; then
        pass_test "$id"
    else
        fail_test "$id" "tools/flint.sh missing emberwell in cmd_build/preview_source/cmd_gate"
    fi
}

# --- F13 Tier 1 (5 tests) ---
t1_f13_flmeta_sidecar_deleted() {
    local id="t1_f13_flmeta_sidecar_deleted"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    if [[ ! -e "${ROOT}/docs/design/studio_v2_mockup.png.flmeta" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "docs/design/studio_v2_mockup.png.flmeta still exists"
    fi
}

t1_f13_zero_flmeta_under_docs() {
    local id="t1_f13_zero_flmeta_under_docs"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local hits
    hits="$(find "${ROOT}/docs" -name '*.flmeta' 2>/dev/null || true)"
    if [[ -z "$hits" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "found .flmeta under docs/: ${hits}"
    fi
}

t1_f13_git_status_docs_no_untracked_flmeta() {
    local id="t1_f13_git_status_docs_no_untracked_flmeta"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local hits
    hits="$(git -C "$ROOT" status --porcelain -- docs/ | grep '\.flmeta$' || true)"
    if [[ -z "$hits" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "git status has .flmeta in docs/: ${hits}"
    fi
}

t1_f13_git_status_docs_design_clean() {
    local id="t1_f13_git_status_docs_design_clean"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local untracked
    untracked="$(git -C "$ROOT" status --porcelain -- docs/design/ | grep '^??' || true)"
    if [[ -z "$untracked" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "untracked files remain in docs/design/: ${untracked}"
    fi
}

t1_f13_retained_mockup_files_valid() {
    local id="t1_f13_retained_mockup_files_valid"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local png="${ROOT}/docs/design/studio_v2_mockup.png"
    local html="${ROOT}/docs/design/studio_v2_mockup.html"
    if [[ -f "$png" ]]; then
        if ! validate_png_dims "$png" 0 0 2>"${TMPD}/${id}.err"; then
            fail_test "$id" "retained studio_v2_mockup.png is invalid PNG"
            return
        fi
    fi
    if [[ -f "$html" ]]; then
        if [[ ! -s "$html" ]] || ! grep -qi '<html' "$html"; then
            fail_test "$id" "retained studio_v2_mockup.html is empty or lacks <html>"
            return
        fi
    fi
    pass_test "$id"
}

# ============================================================================
# TIER 2: BOUNDARY & NEGATIVE CLI / HYGIENE (20 tests: F2 x5, F11 x5, F12 x5, F13 x5)
# ============================================================================

# --- F2 Tier 2 (5 tests) ---
t2_f2_missing_arg_and_no_clobber() {
    local id="t2_f2_missing_arg_and_no_clobber"
    should_run_case "$id" || return 0

    local rc_missing=0
    bash "${ROOT}/tools/flint.sh" new >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc_missing=$?
    if [[ "$rc_missing" -eq 0 ]]; then
        fail_test "$id" "flint.sh new with no arg unexpectedly exited 0"
        return
    fi

    local gdir="${TMPD}/f2_noclobber"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "initial scaffold failed"; return; }
    echo "# sentinel" >>"${gdir}/flint.toml"
    local rc_dup=0
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>"${TMPD}/${id}_dup.err" || rc_dup=$?
    if [[ "$rc_dup" -eq 0 ]] || ! grep -q "# sentinel" "${gdir}/flint.toml"; then
        fail_test "$id" "flint.sh new clobbered or accepted existing directory"
        return
    fi

    local sym_dir="${TMPD}/f2_sym"
    mkdir -p "${sym_dir}" "${TMPD}/real_src"
    ln -s "${TMPD}/real_src" "${sym_dir}/src"
    local rc_sym=0
    bash "${ROOT}/tools/flint.sh" new "$sym_dir" >/dev/null 2>"${TMPD}/${id}_sym.err" || rc_sym=$?
    if [[ "$rc_sym" -ne 0 ]]; then
        pass_test "$id"
    else
        fail_test "$id" "flint.sh new accepted symlinked src dir"
    fi
}

t2_f2_version_pin_mismatch_and_missing_toml() {
    local id="t2_f2_version_pin_mismatch_and_missing_toml"
    should_run_case "$id" || return 0

    local gdir="${TMPD}/f2_ver"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "scaffold failed"; return; }
    python3 -c '
p = "'"${gdir}"'/flint.toml"
s = open(p).read()
import re
s = re.sub(r"flint_version\s*=\s*\"[^\"]+\"", "flint_version = \"4.0.0\"", s)
open(p, "w").write(s)
'
    local rc_ver=0
    (cd "$gdir" && FLINT_ROOT="$ROOT" bash tools/run.sh --headless-smoke) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc_ver=$?
    if [[ "$rc_ver" -eq 0 ]]; then
        fail_test "$id" "tools/run.sh accepted mismatched flint_version 4.0.0"
        return
    fi

    local empty_dir="${TMPD}/f2_empty"
    mkdir -p "$empty_dir"
    local rc_empty=0
    (cd "$empty_dir" && bash "${ROOT}/tools/flint.sh" run) >/dev/null 2>"${TMPD}/${id}_empty.err" || rc_empty=$?
    if [[ "$rc_empty" -ne 0 ]]; then
        pass_test "$id"
    else
        fail_test "$id" "flint.sh run succeeded without flint.toml"
    fi
}

t2_f2_headless_shots_unaffected_by_tweaks_cfg() {
    local id="t2_f2_headless_shots_unaffected_by_tweaks_cfg"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_cfg"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "scaffold failed"; return; }
    local png1="${TMPD}/f2_cfg_clean.png"
    local png2="${TMPD}/f2_cfg_dirty.png"
    (cd "$gdir" && FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --shots --out "$png1") >"${TMPD}/${id}_1.out" 2>&1 || {
        fail_test "$id" "clean shots failed"; return;
    }
    cat >"${gdir}/tweaks.cfg" <<'EOF'
camera.distance = 999.0
visible = true
EOF
    (cd "$gdir" && FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --shots --out "$png2") >"${TMPD}/${id}_2.out" 2>&1 || {
        fail_test "$id" "shots with tweaks.cfg failed"; return;
    }
    if validate_png_dims "$png1" 1280 720 && validate_png_dims "$png2" 1280 720 && cmp -s "$png1" "$png2"; then
        pass_test "$id"
    else
        fail_test "$id" "invalid PNG output or tweaks.cfg leaked into headless --shots"
    fi
}

t2_f2_tiny_window_toml_override() {
    local id="t2_f2_tiny_window_toml_override"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_tiny"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "scaffold failed"; return; }
    python3 -c '
p = "'"${gdir}"'/flint.toml"
s = open(p).read()
s = s.replace("width = 1280", "width = 320").replace("height = 720", "height = 200")
open(p, "w").write(s)
'
    local png="${TMPD}/f2_tiny.png"
    local rc=0
    (cd "$gdir" && FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --shots --out "$png") >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -s "$png" ]] && validate_png_dims "$png" 320 200 2>>"${TMPD}/${id}.err"; then
        pass_test "$id"
    else
        fail_test "$id" "tiny 320x200 override failed rc=${rc}"
    fi
}

t2_f2_flint_sh_build_and_flpk_packed_project() {
    local id="t2_f2_flint_sh_build_and_flpk_packed_project"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/f2_pack"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "scaffold failed"; return; }
    local rc=0
    (cd "$gdir" && bash "${ROOT}/tools/flint.sh" build && bash "${ROOT}/tools/flint.sh" pack) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -ne 0 || ! -f "${gdir}/build/assets.flpk" ]]; then
        fail_test "$id" "build or pack failed rc=${rc}"
        return
    fi
    rm -rf "${gdir}/assets"
    rc=0
    (cd "$gdir" && FLINT_HEADLESS=1 bash "${ROOT}/tools/flint.sh" run --headless-smoke) >>"${TMPD}/${id}.out" 2>>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        pass_test "$id"
    else
        fail_test "$id" "packed project --headless-smoke failed rc=${rc}"
    fi
}

# --- F11 Tier 2 (5 tests) ---
t2_f11_flint_toml_not_ignored() {
    local id="t2_f11_flint_toml_not_ignored"
    should_run_case "$id" || return 0
    if git -C "$ROOT" check-ignore -q "flint.toml"; then
        fail_test "$id" "flint.toml was unexpectedly ignored"
    else
        pass_test "$id"
    fi
}

t2_f11_src_flint_not_ignored() {
    local id="t2_f11_src_flint_not_ignored"
    should_run_case "$id" || return 0
    if git -C "$ROOT" check-ignore -q "src/flint/studio/studio_app.mojo"; then
        fail_test "$id" "src/flint/studio/studio_app.mojo was unexpectedly ignored"
    else
        pass_test "$id"
    fi
}

t2_f11_flint_other_dir_not_ignored() {
    local id="t2_f11_flint_other_dir_not_ignored"
    should_run_case "$id" || return 0
    if git -C "$ROOT" check-ignore -q ".flint_other/file.txt"; then
        fail_test "$id" ".flint_other/file.txt was unexpectedly ignored"
    else
        pass_test "$id"
    fi
}

t2_f11_not_dot_flint_suffix_not_ignored() {
    local id="t2_f11_not_dot_flint_suffix_not_ignored"
    should_run_case "$id" || return 0
    if git -C "$ROOT" check-ignore -q "not.flint"; then
        fail_test "$id" "not.flint was unexpectedly ignored"
    else
        pass_test "$id"
    fi
}

t2_f11_temp_git_repo_rejects_add_without_force() {
    local id="t2_f11_temp_git_repo_rejects_add_without_force"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local repo="${TMPD}/f11_git"
    mkdir -p "${repo}/.flint/autosave"
    cp "${ROOT}/.gitignore" "${repo}/.gitignore"
    echo "1" >"${repo}/.flint/welcome_seen"
    git -C "$repo" init -q
    local rc_noforce=0 rc_force=0
    git -C "$repo" add --dry-run ".flint/welcome_seen" >/dev/null 2>&1 || rc_noforce=$?
    git -C "$repo" add -f --dry-run ".flint/welcome_seen" >/dev/null 2>&1 || rc_force=$?
    if [[ "$rc_noforce" -ne 0 && "$rc_force" -eq 0 ]]; then
        pass_test "$id"
    else
        fail_test "$id" "expected git add --dry-run fail (${rc_noforce}) and -f succeed (${rc_force})"
    fi
}

# --- F12 Tier 2 (5 tests) ---
t2_f12_emberwell_no_display_clean_exit_no_png() {
    local id="t2_f12_emberwell_no_display_clean_exit_no_png"
    should_run_case "$id" || return 0

    local bin=""
    _cli_resolve_emberwell_bin bin || { fail_test "$id" "failed to compile emberwell"; return; }
    local run_ws="${TMPD}/ew_nodisp"
    mkdir -p "$run_ws"
    local rc=0
    (
        cd "$run_ws"
        FLINT_HEADLESS=1 FLINT_BACKEND="" DISPLAY="" WAYLAND_DISPLAY="" "$bin"
    ) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 ]] && grep -q "No display found" "${TMPD}/${id}.out" && [[ ! -e "${run_ws}/build/shots/emberwell.png" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "unexpected exit (${rc}) or output in no-display mode"
    fi
}

t2_f12_emberwell_dangling_out_fallback() {
    local id="t2_f12_emberwell_dangling_out_fallback"
    should_run_case "$id" || return 0

    local bin=""
    _cli_resolve_emberwell_bin bin || { fail_test "$id" "failed to compile emberwell"; return; }
    local run_ws="${TMPD}/ew_dangling"
    mkdir -p "$run_ws"
    local rc=0
    (cd "$run_ws" && "$bin" --shots --out) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -s "${run_ws}/build/shots/emberwell.png" ]] \
        && validate_png_dims "${run_ws}/build/shots/emberwell.png" 1280 720 2>>"${TMPD}/${id}.err"; then
        pass_test "$id"
    else
        fail_test "$id" "dangling --out did not fall back to default PNG (rc=${rc})"
    fi
}

t2_f12_preview_nonexistent_target_exits_1() {
    local id="t2_f12_preview_nonexistent_target_exits_1"
    should_run_case "$id" || return 0

    local rc=0
    bash "${ROOT}/tools/flint.sh" preview nonexistent_target_xyz >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -ne 0 ]] && grep -q "No program at" "${TMPD}/${id}.err"; then
        pass_test "$id"
    else
        fail_test "$id" "preview unknown target returned rc=${rc}"
    fi
}

t2_f12_preview_help_mentions_emberwell_and_exits_1() {
    local id="t2_f12_preview_help_mentions_emberwell_and_exits_1"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local rc=0
    bash "${ROOT}/tools/flint.sh" preview --help >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -ne 0 ]] && grep -q "emberwell" "${TMPD}/${id}.out"; then
        pass_test "$id"
    else
        fail_test "$id" "preview --help missing emberwell or returned 0 (rc=${rc})"
    fi
}

t2_f12_build_force_emberwell_rebuilds() {
    local id="t2_f12_build_force_emberwell_rebuilds"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local rc=0
    bash "${ROOT}/tools/flint.sh" build --force emberwell >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 && -x "${ROOT}/build/flint-emberwell" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "build --force emberwell failed rc=${rc}"
    fi
}

# --- F13 Tier 2 (5 tests) ---
t2_f13_no_flmeta_tracked_in_git_ls_files_docs() {
    local id="t2_f13_no_flmeta_tracked_in_git_ls_files_docs"
    should_run_case "$id" || return 0

    local hits
    hits="$(git -C "$ROOT" ls-files docs/ | grep '\.flmeta$' || true)"
    if [[ -z "$hits" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "tracked .flmeta in docs/: ${hits}"
    fi
}

t2_f13_no_flint_runtime_dir_under_docs() {
    local id="t2_f13_no_flint_runtime_dir_under_docs"
    should_run_case "$id" || return 0

    if [[ ! -d "${ROOT}/docs/.flint" && ! -d "${ROOT}/docs/design/.flint" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "unexpected .flint/ directory under docs/"
    fi
}

t2_f13_no_temp_or_backup_files_under_docs_design() {
    local id="t2_f13_no_temp_or_backup_files_under_docs_design"
    should_run_case "$id" || return 0

    local hits
    hits="$(find "${ROOT}/docs/design" -type f \( -name '*.tmp' -o -name '*.bak' -o -name '*~' \) 2>/dev/null || true)"
    if [[ -z "$hits" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "found temp/backup files in docs/design/: ${hits}"
    fi
}

t2_f13_sync_verify_zero_game_leak_gate() {
    local id="t2_f13_sync_verify_zero_game_leak_gate"
    should_run_case "$id" || return 0

    local rc=0
    bash "${ROOT}/tools/flint.sh" sync --verify >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        pass_test "$id"
    else
        fail_test "$id" "sync --verify failed rc=${rc}"
    fi
}

t2_f13_studio_headless_smoke_and_mcp_stdio_isolated() {
    local id="t2_f13_studio_headless_smoke_and_mcp_stdio_isolated"
    should_run_case "$id" || return 0

    local studio_bin="${ROOT}/build/flint-studio"
    local studio_src="${ROOT}/examples/studio/main.mojo"
    if [[ ! -x "$studio_bin" || "$studio_src" -nt "$studio_bin" ]]; then
        if [[ "$BASELINE_ONLY" -eq 1 ]]; then
            skip_baseline_test "$id" "built build/flint-studio (skipped slow compile in --baseline-only)"
            return 0
        fi
        bash "${ROOT}/tools/flint.sh" build studio >"${TMPD}/${id}_build.out" 2>"${TMPD}/${id}_build.err" || {
            fail_test "$id" "tools/flint.sh build studio failed"; return;
        }
    fi

    local ws="${TMPD}/studio_iso"
    mkdir -p "$ws" "${TMPD}/xdg_state"
    local png="${ws}/studio_smoke.png"
    local rc=0
    (
        cd "$ws"
        XDG_STATE_HOME="${TMPD}/xdg_state" FLINT_MOJO_BIN="$MOJO_BIN" FLINT_AGENT=off \
            timeout -k 5 120 "$studio_bin" --headless-smoke --out "$png"
    ) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -ne 0 ]] || ! validate_png_dims "$png" 1280 720 2>>"${TMPD}/${id}.err"; then
        fail_test "$id" "flint-studio --headless-smoke failed rc=${rc}"
        return
    fi

    local mcp_out="${TMPD}/${id}_mcp.out"
    rc=0
    (
        cd "$ws"
        printf '%s\n' \
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"e2e"}}}' \
            '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
            | XDG_STATE_HOME="${TMPD}/xdg_state" FLINT_MOJO_BIN="$MOJO_BIN" FLINT_AGENT=off \
                timeout -k 5 60 "$studio_bin" --mcp-stdio
    ) >"$mcp_out" 2>"${TMPD}/${id}_mcp.err" || rc=$?
    if [[ "$rc" -eq 0 ]] && grep -q '"id":1' "$mcp_out" && grep -q '"id":2' "$mcp_out"; then
        pass_test "$id"
    else
        fail_test "$id" "flint-studio --mcp-stdio failed rc=${rc}"
    fi
}

# ============================================================================
# TIER 3: CROSS-FEATURE CLI + HYGIENE PAIRWISE (4 tests)
# ============================================================================

t3_f1_f2_scaffold_tweaks_gpu_ui_draw_list_roundtrip() {
    local id="t3_f1_f2_scaffold_tweaks_gpu_ui_draw_list_roundtrip"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1"; return 0; fi

    local gdir="${TMPD}/t3_f1_f2_game"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "scaffold failed"; return; }
    local probe_src="${gdir}/src/probe_tweaks.mojo"
    cat >"$probe_src" <<'MOJO'
from std.testing import assert_equal, assert_true
from flint.app import AppConfig, EngineApp, Resource, Resources, STAGE_UPDATE
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins
from flint.core.jobs import JobPool
from flint.devtools.tweaks import TweakPanel, TWEAK_KEY_TOGGLE
from flint.ecs import ParallelCommands, World, comp_hash64
from flint.input.plugin import InputStateResource
from flint.render.font import SdfFont
from flint.render.plugin import RenderPluginStateResource
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD

@fieldwise_init
struct ProbeUiStats(Resource, Copyable, ImplicitlyCopyable, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("e2e.probe.ProbeUiStats")
    var emitted_prims: Int

def _sys_probe(
    _w: Pointer[World, MutAnyOrigin],
    r_ptr: Pointer[Resources, MutAnyOrigin],
    _p: Pointer[JobPool, MutAnyOrigin],
    _c: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref res = r_ptr[unsafe_offset=0]
    var tp = res.get_ptr_mut[TweakPanel]()
    var inp = res.get_ptr_mut[InputStateResource]()
    var rps = res.get_ptr_mut[RenderPluginStateResource]()
    var stats = res.get_ptr_mut[ProbeUiStats]()
    if tp and inp and rps:
        _ = tp.value()[unsafe_offset=0].handle_input(inp.value()[unsafe_offset=0].input)
        tp.value()[unsafe_offset=0].render(rps.value()[unsafe_offset=0].ui_draw_list, 640, 360, -1, SdfFont())
        if stats and tp.value()[unsafe_offset=0].visible:
            stats.value()[unsafe_offset=0].emitted_prims = rps.value()[unsafe_offset=0].ui_draw_list.count()

def main() raises:
    var app = EngineApp(AppConfig(title="Probe", headless=True))
    add_game_plugins(app, GameRuntimeConfig("Probe", 640, 360, headless=True, render_tier=RENDER_TIER_0_HEADLESS_SIMD))
    var panel = TweakPanel(path="tweaks.cfg", visible=False)
    _ = panel.number("camera.distance", 12.0, 2.0, 40.0, 0.5)
    app.insert_resource[TweakPanel](panel^)
    app.insert_resource[ProbeUiStats](ProbeUiStats(0))
    _ = app.add_system(STAGE_UPDATE, "probe_tweaks", _sys_probe)

    var inp = app.resources.get_ptr_mut[InputStateResource]()
    assert_true(Bool(inp))
    inp.value()[unsafe_offset=0].input.set_key(TWEAK_KEY_TOGGLE, True)
    app.step_one_frame(Float32(1.0 / 60.0))

    var stats = app.resources.get_ptr[ProbeUiStats]()
    assert_true(Bool(stats))
    assert_true(stats.value()[unsafe_offset=0].emitted_prims > 0)

    var tp = app.resources.get_ptr_mut[TweakPanel]()
    assert_true(tp.value()[unsafe_offset=0].visible)
    assert_true(tp.value()[unsafe_offset=0].set("camera.distance", 21.5))
    assert_true(tp.value()[unsafe_offset=0].save())

    # Reload into fresh panel
    var reloaded = TweakPanel(path="tweaks.cfg", visible=False)
    _ = reloaded.number("camera.distance", 12.0, 2.0, 40.0, 0.5)
    assert_equal(reloaded.load(), 1)
    assert_equal(reloaded.get("camera.distance"), Float32(21.5))

    var rps = app.resources.get_ptr[RenderPluginStateResource]()
    assert_equal(rps.value()[unsafe_offset=0].ui_draw_list.count(), 0)
    app.shutdown()
MOJO
    local probe_bin="${TMPD}/bin/probe_t3_f1_f2"
    if compile_mojo_harness "$probe_src" "$probe_bin" "$OPT" "${TMPD}/${id}_build.log"; then
        local rc=0
        (cd "$gdir" && timeout -k 5 60 "$probe_bin") >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
        if [[ "$rc" -eq 0 ]]; then
            pass_test "$id"
        else
            fail_test "$id" "probe exited rc=${rc}"
        fi
    else
        fail_test "$id" "probe failed to compile: $(tail -n 5 "${TMPD}/${id}_build.log" | tr '\n' ' ')"
    fi
}

t3_f2_f12_scaffold_and_emberwell_both_render_and_preview() {
    local id="t3_f2_f12_scaffold_and_emberwell_both_render_and_preview"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1+M3"; return 0; fi

    local gdir="${TMPD}/t3_f2_f12_game"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >/dev/null 2>&1 || { fail_test "$id" "scaffold failed"; return; }
    local p_game="${TMPD}/t3_game.png"
    local p_ew="${TMPD}/t3_ew.png"
    if _cli_run_preview_headless "$gdir" "$p_game" "${TMPD}/${id}_g.log" 480 \
        && _cli_run_preview_headless "emberwell" "$p_ew" "${TMPD}/${id}_ew.log" 480 \
        && validate_png_dims "$p_game" 1280 720 \
        && validate_png_dims "$p_ew" 1280 720; then
        pass_test "$id"
    else
        fail_test "$id" "preview or PNG validation failed for scaffold + emberwell"
    fi
}

t3_f11_f3_studio_headless_in_temp_git_repo_keeps_status_clean() {
    local id="t3_f11_f3_studio_headless_in_temp_git_repo_keeps_status_clean"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local studio_bin="${ROOT}/build/flint-studio"
    if [[ ! -x "$studio_bin" ]]; then
        bash "${ROOT}/tools/flint.sh" build studio >"${TMPD}/${id}_build.log" 2>&1 || {
            fail_test "$id" "build studio failed"; return;
        }
    fi
    local repo="${TMPD}/t3_studio_git"
    mkdir -p "$repo" "${TMPD}/xdg_state"
    cp "${ROOT}/.gitignore" "${repo}/.gitignore"
    git -C "$repo" init -q
    git -C "$repo" config user.email "e2e@flint.local"
    git -C "$repo" config user.name "Flint E2E"
    git -C "$repo" add .gitignore
    git -C "$repo" commit -q -m "init"

    local out_png="${TMPD}/t3_studio_git.png"
    local rc=0
    (
        cd "$repo"
        XDG_STATE_HOME="${TMPD}/xdg_state" FLINT_MOJO_BIN="$MOJO_BIN" FLINT_AGENT=off \
            timeout -k 5 120 "$studio_bin" --headless-smoke --out "$out_png"
    ) >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    local dirty
    dirty="$(git -C "$repo" status --porcelain)"
    if [[ "$rc" -eq 0 && -z "$dirty" ]] && validate_png_dims "$out_png" 1280 720; then
        pass_test "$id"
    else
        fail_test "$id" "studio dirty git status (${dirty}) or rc=${rc}"
    fi
}

t3_f12_f14_emberwell_studio_sync_coexist_cleanly() {
    local id="t3_f12_f14_emberwell_studio_sync_coexist_cleanly"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M3"; return 0; fi

    local rc=0
    bash "${ROOT}/tools/flint.sh" sync --verify >"${TMPD}/${id}.out" 2>"${TMPD}/${id}.err" || rc=$?
    if [[ "$rc" -ne 0 ]]; then fail_test "$id" "sync --verify failed"; return; fi
    bash "${ROOT}/tools/flint.sh" build emberwell >>"${TMPD}/${id}.out" 2>>"${TMPD}/${id}.err" || {
        fail_test "$id" "build emberwell failed"; return;
    }
    local flmeta
    flmeta="$(find "${ROOT}/docs" -name '*.flmeta' 2>/dev/null || true)"
    local untracked_flint
    untracked_flint="$(git -C "$ROOT" status --porcelain | grep -E '^\?\? \.flint/?$' || true)"
    if [[ -z "$flmeta" && -z "$untracked_flint" ]]; then
        pass_test "$id"
    else
        fail_test "$id" "hygiene check failed after build (flmeta=${flmeta}, flint=${untracked_flint})"
    fi
}

# ============================================================================
# TIER 4: REAL-WORLD END-USER CLI + HYGIENE LIFECYCLE (1 scenario)
# ============================================================================

t4_wf_cli_new_game_emberwell_and_repo_hygiene() {
    local id="t4_wf_cli_new_game_emberwell_and_repo_hygiene"
    should_run_case "$id" || return 0
    if [[ "$BASELINE_ONLY" -eq 1 ]]; then skip_baseline_test "$id" "M1+M3"; return 0; fi

    local gdir="${TMPD}/t4_my_game"
    bash "${ROOT}/tools/flint.sh" new "$gdir" >"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "new failed"; return; }
    grep -q "TweakPanel" "${gdir}/src/main.mojo" || { fail_test "$id" "no TweakPanel in new game"; return; }
    (cd "$gdir" && bash "${ROOT}/tools/flint.sh" build) >>"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "game build failed"; return; }
    (cd "$gdir" && FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --headless-smoke) >>"${TMPD}/${id}.log" 2>&1 || {
        fail_test "$id" "game headless-smoke failed"; return;
    }
    local game_png="${TMPD}/t4_game.png"
    (cd "$gdir" && FLINT_ROOT="$ROOT" FLINT_HEADLESS=1 bash tools/run.sh --shots --out "$game_png") >>"${TMPD}/${id}.log" 2>&1 || {
        fail_test "$id" "game shots failed"; return;
    }
    validate_png_dims "$game_png" 1280 720 2>>"${TMPD}/${id}.log" || { fail_test "$id" "game PNG invalid"; return; }

    local prev_png="${TMPD}/t4_game_prev.png"
    _cli_run_preview_headless "$gdir" "$prev_png" "${TMPD}/${id}_prev.log" 480 || {
        fail_test "$id" "game preview failed"; return;
    }
    validate_png_dims "$prev_png" 1280 720 2>>"${TMPD}/${id}.log" || { fail_test "$id" "game preview PNG invalid"; return; }

    bash "${ROOT}/tools/flint.sh" sync --verify >>"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "sync --verify failed"; return; }
    bash "${ROOT}/tools/flint.sh" build emberwell >>"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "build emberwell failed"; return; }
    bash "${ROOT}/tools/flint.sh" build studio >>"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "build studio failed"; return; }

    local repo="${TMPD}/t4_hygiene_repo"
    mkdir -p "$repo" "${TMPD}/xdg_state"
    cp "${ROOT}/.gitignore" "${repo}/.gitignore"
    git -C "$repo" init -q
    git -C "$repo" config user.email "e2e@flint.local"
    git -C "$repo" config user.name "Flint E2E"
    git -C "$repo" add .gitignore
    git -C "$repo" commit -q -m "base"

    local st_png="${TMPD}/t4_studio.png"
    local ew_png="${TMPD}/t4_ew.png"
    (
        cd "$repo"
        XDG_STATE_HOME="${TMPD}/xdg_state" FLINT_MOJO_BIN="$MOJO_BIN" FLINT_AGENT=off \
            timeout -k 5 120 "${ROOT}/build/flint-studio" --headless-smoke --out "$st_png"
    ) >>"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "studio smoke failed"; return; }
    (
        cd "$repo"
        timeout -k 5 120 "${ROOT}/build/flint-emberwell" --headless-smoke --out "$ew_png"
    ) >>"${TMPD}/${id}.log" 2>&1 || { fail_test "$id" "emberwell smoke failed"; return; }

    validate_png_dims "$st_png" 1280 720 2>>"${TMPD}/${id}.log" || { fail_test "$id" "studio PNG invalid"; return; }
    validate_png_dims "$ew_png" 1280 720 2>>"${TMPD}/${id}.log" || { fail_test "$id" "emberwell PNG invalid"; return; }

    if [[ -n "$(git -C "$repo" status --porcelain)" ]]; then
        fail_test "$id" "temp git repo status dirty after studio run"
        return
    fi
    if [[ -n "$(find "${ROOT}/docs" -name '*.flmeta' 2>/dev/null || true)" ]]; then
        fail_test "$id" "found .flmeta under docs/"
        return
    fi
    if [[ -n "$(git -C "$ROOT" status --porcelain -- docs/design/ | grep '^??' || true)" ]]; then
        fail_test "$id" "untracked files in docs/design/"
        return
    fi
    pass_test "$id"
}

run_cli_hygiene_tier() {
    local tier="$1"
    if [[ "$tier" == "1" || "$tier" == "all" ]]; then
        t1_f2_scaffold_succeeds_and_imports_tweaks
        t1_f2_scaffold_compiles_strict_werror
        t1_f2_scaffold_headless_smoke_zero_crash
        t1_f2_scaffold_shots_png_valid
        t1_f2_scaffold_tweaks_wired_before_stage_last
        t1_f11_gitignore_contains_flint_dir
        t1_f11_git_check_ignore_flint_root
        t1_f11_git_check_ignore_recent_scenes_and_welcome
        t1_f11_git_check_ignore_autosave_flscnb
        t1_f11_git_status_no_untracked_flint
        t1_f12_build_emberwell_succeeds
        t1_f12_emberwell_headless_smoke_png_valid
        t1_f12_emberwell_shots_png_valid
        t1_f12_preview_emberwell_resolves_and_runs_headless
        t1_f12_tools_flint_sh_wires_emberwell_build_all_and_gate
        t1_f13_flmeta_sidecar_deleted
        t1_f13_zero_flmeta_under_docs
        t1_f13_git_status_docs_no_untracked_flmeta
        t1_f13_git_status_docs_design_clean
        t1_f13_retained_mockup_files_valid
    fi
    if [[ "$tier" == "2" || "$tier" == "all" ]]; then
        t2_f2_missing_arg_and_no_clobber
        t2_f2_version_pin_mismatch_and_missing_toml
        t2_f2_headless_shots_unaffected_by_tweaks_cfg
        t2_f2_tiny_window_toml_override
        t2_f2_flint_sh_build_and_flpk_packed_project
        t2_f11_flint_toml_not_ignored
        t2_f11_src_flint_not_ignored
        t2_f11_flint_other_dir_not_ignored
        t2_f11_not_dot_flint_suffix_not_ignored
        t2_f11_temp_git_repo_rejects_add_without_force
        t2_f12_emberwell_no_display_clean_exit_no_png
        t2_f12_emberwell_dangling_out_fallback
        t2_f12_preview_nonexistent_target_exits_1
        t2_f12_preview_help_mentions_emberwell_and_exits_1
        t2_f12_build_force_emberwell_rebuilds
        t2_f13_no_flmeta_tracked_in_git_ls_files_docs
        t2_f13_no_flint_runtime_dir_under_docs
        t2_f13_no_temp_or_backup_files_under_docs_design
        t2_f13_sync_verify_zero_game_leak_gate
        t2_f13_studio_headless_smoke_and_mcp_stdio_isolated
    fi
    if [[ "$tier" == "3" || "$tier" == "all" ]]; then
        t3_f1_f2_scaffold_tweaks_gpu_ui_draw_list_roundtrip
        t3_f2_f12_scaffold_and_emberwell_both_render_and_preview
        t3_f11_f3_studio_headless_in_temp_git_repo_keeps_status_clean
        t3_f12_f14_emberwell_studio_sync_coexist_cleanly
    fi
    if [[ "$tier" == "4" || "$tier" == "all" ]]; then
        t4_wf_cli_new_game_emberwell_and_repo_hygiene
    fi
}
