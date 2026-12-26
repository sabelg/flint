#!/usr/bin/env bash
# Shared toolchain, build cache, PATH isolation, and reporting helpers for R1-R7 E2E suite.

if [[ -z "${ROOT:-}" ]]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
export ROOT
export PY_VERIFY="${PY_VERIFY:-${ROOT}/tests/e2e_opaque/r1_r7_suite/py_verify.py}"

R1_R7_PASS=${R1_R7_PASS:-0}
R1_R7_FAIL=${R1_R7_FAIL:-0}
R1_R7_SKIP=${R1_R7_SKIP:-0}
R1_R7_TOTAL=${R1_R7_TOTAL:-0}
R1_R7_DRY_RUN=${R1_R7_DRY_RUN:-0}
R1_R7_LIST=${R1_R7_LIST:-0}
R1_R7_FILTER=${R1_R7_FILTER:-}
MOJO_BIN="${MOJO_BIN:-}"

r1_r7_resolve_mojo() {
    if [[ -n "${MOJO:-}" && -x "${MOJO}" ]]; then
        MOJO_BIN="${MOJO}"
        local maybe_prefix
        maybe_prefix="$(cd "$(dirname "${MOJO_BIN}")/.." && pwd)"
        if [[ -d "${maybe_prefix}/lib" ]]; then
            export MOJO_PREFIX="${MOJO_PREFIX:-$maybe_prefix}"
            if [[ -d "${maybe_prefix}/share/max" ]]; then
                export MODULAR_HOME="${MODULAR_HOME:-${maybe_prefix}/share/max}"
            fi
            case ":${LD_LIBRARY_PATH:-}:" in
                *":${maybe_prefix}/lib:"*) ;;
                *) export LD_LIBRARY_PATH="${maybe_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
            esac
        fi
        export MOJO="$MOJO_BIN"
        export MOJO_BIN
    else
        local candidate=""
        local found=0
        for candidate in \
            "${ROOT}/.pixi/envs/default" \
            "${ROOT}/../.pixi/envs/default" \
            "${HOME}/.pixi/envs/turbomojo"; do
            if [[ -x "${candidate}/bin/mojo" ]]; then
                export MOJO_PREFIX="$candidate"
                export MODULAR_HOME="${candidate}/share/max"
                case ":${LD_LIBRARY_PATH:-}:" in
                    *":${candidate}/lib:"*) ;;
                    *) export LD_LIBRARY_PATH="${candidate}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
                esac
                MOJO_BIN="${candidate}/bin/mojo"
                export MOJO="$MOJO_BIN"
                export MOJO_BIN
                found=1
                break
            fi
        done

        if [[ "$found" -eq 0 ]]; then
            if command -v mojo >/dev/null 2>&1; then
                MOJO_BIN="$(command -v mojo)"
                export MOJO="$MOJO_BIN"
                export MOJO_BIN
            else
                echo "[r1_r7_e2e] ERROR: Mojo 1.3 compiler not found." >&2
                return 1
            fi
        fi
    fi

    # Post-link binary metadata (`flint.core.build_info`) carries the build stamp;
    # no generated `build_stamp.mojo` is required (#027).
    return 0
}

r1_r7_build_mojo() {
    local src_mojo="$1"
    local out_name="$2"
    local opt="${FLINT_E2E_OPT:--O3}"
    local build_dir="${ROOT}/build/e2e_opaque_r1_r7"
    local out_bin="${build_dir}/${out_name}"
    local opt_sidecar="${out_bin}.opt"
    local log_path="${build_dir}/${out_name}.compile.log"

    if [[ ! -f "$src_mojo" ]]; then
        echo "[r1_r7_e2e] ERROR: Missing Mojo source: ${src_mojo}" >&2
        return 1
    fi

    if [[ -z "${MOJO_BIN:-}" ]]; then
        r1_r7_resolve_mojo || return 1
    fi

    mkdir -p "$build_dir"

    local need_build=0
    if [[ ! -x "$out_bin" || ! -f "$opt_sidecar" ]]; then
        need_build=1
    elif [[ "$(cat "$opt_sidecar" 2>/dev/null || true)" != "$opt" ]]; then
        need_build=1
    elif [[ "$src_mojo" -nt "$out_bin" ]]; then
        need_build=1
    elif find "${ROOT}/src/flint" -type f -name '*.mojo' -newer "$out_bin" -print -quit 2>/dev/null | grep -q .; then
        need_build=1
    fi

    if [[ "$need_build" -eq 0 ]]; then
        return 0
    fi

    local tmp_bin="${out_bin}.tmp.$$"
    if "$MOJO_BIN" build -I "${ROOT}/src" -I "${ROOT}/tests" "$opt" --fp-mode contract=off --Werror "$src_mojo" -o "$tmp_bin" >"$log_path" 2>&1; then
        printf '%s\n' "$opt" >"$opt_sidecar"
        mv -f "$tmp_bin" "$out_bin"
        return 0
    fi

    rm -f "$tmp_bin"
    echo "[r1_r7_e2e] Compile failed for ${src_mojo} (${opt} --Werror):" >&2
    tail -n 30 "$log_path" >&2 || true
    return 1
}

r1_r7_make_tmpdir() {
    mktemp -d -- "${TMPDIR:-/tmp}/flint_e2e_r1_r7.XXXXXX"
}

r1_r7_make_no_external_path_bin_dir() {
    local dir="$1"
    mkdir -p "$dir"
    local tool
    for tool in node python python3 ffmpeg; do
        cat >"${dir}/${tool}" <<EOF
#!/usr/bin/env bash
echo "[FORBIDDEN EXTERNAL TOOL] ${tool} invoked with args: \$*" >&2
exit 99
EOF
        chmod 755 "${dir}/${tool}"
    done
}

r1_r7_should_run() {
    local id="$1"
    if [[ -z "${R1_R7_FILTER:-}" ]]; then
        return 0
    fi
    if [[ "$id" =~ $R1_R7_FILTER ]]; then
        return 0
    fi
    return 1
}

r1_r7_record_pass() {
    local id="$1"
    local desc="${2:-}"
    R1_R7_PASS=$((R1_R7_PASS + 1))
    R1_R7_TOTAL=$((R1_R7_TOTAL + 1))
    echo "[PASS] ${id}: ${desc}"
}

r1_r7_record_fail() {
    local id="$1"
    local desc="${2:-failed}"
    R1_R7_FAIL=$((R1_R7_FAIL + 1))
    R1_R7_TOTAL=$((R1_R7_TOTAL + 1))
    echo "[FAIL] ${id}: ${desc}" >&2
}

r1_r7_record_skip() {
    local id="$1"
    local desc="${2:-skipped}"
    R1_R7_SKIP=$((R1_R7_SKIP + 1))
    echo "[SKIP] ${id}: ${desc}"
}

r1_r7_run_case() {
    local id="$1"
    local desc="$2"
    shift 2

    if ! r1_r7_should_run "$id"; then
        return 0
    fi

    if [[ "${R1_R7_LIST:-0}" -eq 1 ]]; then
        echo "[LIST] ${id}: ${desc}"
        return 0
    fi

    if [[ "${R1_R7_DRY_RUN:-0}" -eq 1 ]]; then
        echo "[DRY-RUN] ${id}: ${desc}"
        return 0
    fi

    if "$@"; then
        r1_r7_record_pass "$id" "$desc"
        return 0
    else
        local rc=$?
        r1_r7_record_fail "$id" "${desc} (exit=${rc})"
        return 0
    fi
}

r1_r7_summary() {
    echo "----------------------------------------------------------------"
    echo "[SUMMARY] pass=${R1_R7_PASS} fail=${R1_R7_FAIL} skip=${R1_R7_SKIP} total=${R1_R7_TOTAL}"
    if [[ "${R1_R7_LIST:-0}" -eq 1 || "${R1_R7_DRY_RUN:-0}" -eq 1 ]]; then
        return 0
    fi
    if [[ "$R1_R7_FAIL" -eq 0 && "$R1_R7_PASS" -gt 0 ]]; then
        return 0
    fi
    if [[ "$R1_R7_FAIL" -eq 0 && -n "${R1_R7_FILTER:-}" && "$R1_R7_TOTAL" -eq 0 ]]; then
        echo "[WARN] Filter '${R1_R7_FILTER}' matched 0 cases." >&2
        return 0
    fi
    return 1
}
