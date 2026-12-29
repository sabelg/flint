#!/usr/bin/env bash
set -euo pipefail

CALLER_PWD="$(pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MOJO_BIN=""
FLINT_FORCE_BUILD="${FLINT_FORCE_BUILD:-0}"
FLINT_BUILD_JOBS="${FLINT_BUILD_JOBS:-1}"

# Resolve Mojo 1.3 toolchain in current shell (never inside $(...) so exports persist)
resolve_mojo() {
    if [[ -n "${MOJO:-}" && -x "${MOJO}" ]]; then
        MOJO_BIN="${MOJO}"
        return
    fi
    local common_prefix=""
    local _git_common
    _git_common="$(git -C "${ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "$_git_common" ]]; then
        [[ "$_git_common" == /* ]] || _git_common="${ROOT}/${_git_common}"
        common_prefix="$(cd "$(dirname "$_git_common")" 2>/dev/null && pwd)/.pixi/envs/default"
    fi
    local candidate_prefix
    for candidate_prefix in \
        "${ROOT}/.pixi/envs/default" \
        "${common_prefix}" \
        "${ROOT}/../.pixi/envs/default" \
        "${HOME}/.pixi/envs/turbomojo"; do
        if [[ -n "${candidate_prefix}" && -x "${candidate_prefix}/bin/mojo" ]]; then
            export MOJO_PREFIX="${candidate_prefix}"
            export MODULAR_HOME="${candidate_prefix}/share/max"
            export LD_LIBRARY_PATH="${candidate_prefix}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            MOJO_BIN="${candidate_prefix}/bin/mojo"
            return
        fi
    done
    if command -v mojo >/dev/null 2>&1; then
        MOJO_BIN="$(command -v mojo)"
        return
    fi
    echo "[Flint] ERROR: Mojo 1.3 compiler not found. Run 'pixi install' or set MOJO=/path/to/mojo." >&2
    exit 1
}

read_flint_toml_value() {
    local file="$1"
    local section="$2"
    local key="$3"
    local skip_empty="${4:-0}"
    [[ -f "$file" ]] || return 1
    if command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_cli.py" ]]; then
        local py_args=("${ROOT}/tools/flint_cli.py" "toml-get" "$file" "$section" "$key")
        [[ "$skip_empty" == "1" ]] && py_args+=("--skip-empty")
        python3 "${py_args[@]}"
        return $?
    fi
    awk -v sec="[$section]" -v k="$key" -v skip_empty="$skip_empty" '
        function strip_toml_comment(s,    i, n, ch, q, esc, sq) {
            sq = sprintf("%c", 39)
            n = length(s)
            q = ""
            esc = 0
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (q == "") {
                    if (ch == "#") return substr(s, 1, i - 1)
                    if (ch == "\"" || ch == sq) { q = ch; esc = 0 }
                } else if (q == "\"") {
                    if (esc) esc = 0
                    else if (ch == "\\") esc = 1
                    else if (ch == "\"") q = ""
                } else if (ch == sq) {
                    q = ""
                }
            }
            return s
        }
        BEGIN { in_sec = 0; found = 0 }
        { gsub(/\r$/, "") }
        /^[[:space:]]*\[/ {
            hdr = strip_toml_comment($0)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", hdr)
            in_sec = (hdr == sec)
            next
        }
        in_sec {
            line = strip_toml_comment($0)
            eq = index(line, "=")
            if (eq > 0) {
                key_part = substr(line, 1, eq - 1)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", key_part)
                if (key_part == k) {
                    val = substr(line, eq + 1)
                    gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)
                    n = length(val)
                    q = sprintf("%c", 39)
                    if (n >= 2 && ((substr(val, 1, 1) == "\"" && substr(val, n, 1) == "\"") || (substr(val, 1, 1) == q && substr(val, n, 1) == q))) {
                        val = substr(val, 2, n - 2)
                    }
                    if (skip_empty == "1" && val == "") {
                        next
                    }
                    print val
                    found = 1
                    exit 0
                }
            }
        }
        END { if (!found) exit 1 }
    ' "$file"
}

validate_project_flint_version() {
    local toml_file="$1"
    local flint_root="${2:-$ROOT}"
    [[ -f "$toml_file" ]] || return 0
    local pin=""
    pin="$(read_flint_toml_value "$toml_file" "engine" "flint_version" || true)"
    pin="${pin#"${pin%%[![:space:]]*}"}"
    pin="${pin%"${pin##*[![:space:]]}"}"
    [[ -n "$pin" ]] || return 0

    local engine_commit="dev"
    if git -C "$flint_root" rev-parse --short HEAD >/dev/null 2>&1; then
        engine_commit="$(git -C "$flint_root" rev-parse --short HEAD)"
    elif [[ -f "${flint_root}/src/flint/core/build_stamp.mojo" ]]; then
        engine_commit="$(awk -F'"' '/BUILD_COMMIT/{print $2; exit}' "${flint_root}/src/flint/core/build_stamp.mojo" || echo "dev")"
    fi

    local op="" rest="$pin"
    case "$rest" in
        ">="*|"<="*|"=="*|"~="*) op="${rest:0:2}"; rest="${rest#??}" ;;
        ">"*|"<"*|"="*|"~"*|"^"*) op="${rest:0:1}"; rest="${rest#?}" ;;
    esac
    rest="${rest#"${rest%%[![:space:]]*}"}"
    if [[ "$rest" == v* || "$rest" == V* ]]; then
        rest="${rest#?}"
    fi

    local ver_part="$rest" commit_part=""
    if [[ "$rest" == *"+"* ]]; then
        ver_part="${rest%%+*}"
        commit_part="${rest#*+}"
    fi
    ver_part="${ver_part%%-*}"

    if [[ ! "$ver_part" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]]; then
        echo "[Flint] ERROR: flint_version invalid '${pin}' in ${toml_file}." >&2
        return 1
    fi
    local maj="" min="0" pat="0" extra_ver=""
    IFS='.' read -r maj min pat extra_ver <<<"$ver_part"
    min="${min:-0}"
    pat="${pat:-0}"
    if [[ -z "$maj" || -n "$extra_ver" || ! "$maj" =~ ^[0-9]+$ || ! "$min" =~ ^[0-9]+$ || ! "$pat" =~ ^[0-9]+$ ]]; then
        echo "[Flint] ERROR: flint_version invalid '${pin}' in ${toml_file}." >&2
        return 1
    fi

    local eng_maj=5 eng_min=0 eng_pat=0
    local cmp=0
    if (( eng_maj != 10#$maj )); then
        if (( eng_maj > 10#$maj )); then cmp=1; else cmp=-1; fi
    elif (( eng_min != 10#$min )); then
        if (( eng_min > 10#$min )); then cmp=1; else cmp=-1; fi
    elif (( eng_pat != 10#$pat )); then
        if (( eng_pat > 10#$pat )); then cmp=1; else cmp=-1; fi
    fi

    local ver_ok=0
    case "$op" in
        ">=") if (( cmp >= 0 )); then ver_ok=1; fi ;;
        ">")  if (( cmp > 0 )); then ver_ok=1; fi ;;
        "<=") if (( cmp <= 0 )); then ver_ok=1; fi ;;
        "<")  if (( cmp < 0 )); then ver_ok=1; fi ;;
        "^"|"~"|"~=") if (( 10#$maj == eng_maj && cmp >= 0 )); then ver_ok=1; fi ;;
        *)    if (( cmp == 0 )); then ver_ok=1; fi ;;
    esac
    if [[ "$ver_ok" -ne 1 ]]; then
        echo "[Flint] ERROR: flint_version mismatch: project requires '${pin}', incompatible with Flint Engine ${eng_maj}.${eng_min}.${eng_pat}+${engine_commit}." >&2
        return 1
    fi

    commit_part="${commit_part#"${commit_part%%[![:space:]]*}"}"
    commit_part="${commit_part%"${commit_part##*[![:space:]]}"}"
    if [[ -n "$commit_part" && "$commit_part" != "dirty" && "$engine_commit" != "dev" && "$commit_part" != "$engine_commit" ]]; then
        echo "[Flint] ERROR: flint_version commit mismatch: project pins '${pin}', engine commit is '${engine_commit}'." >&2
        return 1
    fi
    return 0
}

_flint_has_mojopkgs() {
    # Enable the whole-engine cache only when a root package is present.
    # The independently built subsystem layers cover a subset of Flint.
    local pkgs="${ROOT}/build/pkgs"
    [[ ! -f "$pkgs/flint/__init__.mojo" ]] || return 1
    [[ ( -f "$pkgs/flint.mojoc" && -s "$pkgs/flint.mojoc" ) ||
       ( -f "$pkgs/flint.mojopkg" && -s "$pkgs/flint.mojopkg" ) ]]
}

_flint_effective_use_mojopkg() {
    local want="${FLINT_USE_MOJOPKG:-1}"
    if [[ "$want" == "1" ]] && _flint_has_mojopkgs; then
        printf '1'
    else
        printf '0'
    fi
}

_flint_gc_linker_flag() {
    if [[ "$(uname -s 2>/dev/null || echo Linux)" == "Darwin" ]]; then
        printf '%s' "-dead_strip"
    else
        printf '%s' "--gc-sections"
    fi
}

compute_opt_tag() {
    local opt="${1:--O3}"
    local emit_shared="${2:-0}"
    local eff_pkg
    eff_pkg="$(_flint_effective_use_mojopkg)"
    local opt_tag="${opt}|relinc_v2|werror=${FLINT_WERROR:-1}|fp=${FLINT_DETERMINISTIC_FP:-1}|strip=${FLINT_STRIP_SOURCE_PATHS:-0}|mojopkg=${eff_pkg}|gc=${FLINT_GC_SECTIONS:-1}"
    [[ "$emit_shared" != "1" ]] || opt_tag+="|shared=1"
    [[ "${FLINT_PACKAGE_LINE_TABLES:-0}" != 1 ]] || opt_tag+="|lines=1"
    [[ -z "${_flint_player_pin:-}" ]] || opt_tag+="|plugin_pubkey=${_flint_player_pin}"
    # Studio enforces the project commit pin. A cached host from a previous
    # checkout cannot open a newly scaffolded project, even with identical sources.
    if [[ "${3:-}" == "${ROOT}/examples/studio/main.mojo" ]]; then
        opt_tag+="|studio=$(_compute_flint_build_stamp)"
    fi
    # Exclude build_stamp.mojo by default so regenerating build provenance does not bust every cached binary.
    if [[ "${FLINT_STAMP_IN_OPT_TAG:-0}" == "1" ]]; then
        local stamp_file="${ROOT}/src/flint/core/build_stamp.mojo"
        local stamp_sig="missing"
        if [[ -f "$stamp_file" ]]; then
            stamp_sig="$(sha256sum "$stamp_file" 2>/dev/null | awk '{print substr($1, 1, 16)}' || true)"
            [[ -n "$stamp_sig" ]] || stamp_sig="present"
        fi
        opt_tag+="|stamp=${stamp_sig}"
    fi
    printf '%s' "$opt_tag"
}

is_binary_fresh() {
    local src="$1"
    local out="$2"
    local extra_inc="${3-__DEFAULT_TESTS__}"
    local opt="${4:--O3}"
    local emit_shared="${5:-0}"
    [[ "${FLINT_FORCE_BUILD:-0}" == "1" ]] && return 1
    if [[ "$emit_shared" -eq 1 ]]; then
        [[ -s "$out" ]] || return 1
    else
        [[ -x "$out" ]] || return 1
    fi
    [[ -f "${out}.opt" ]] || return 1
    local opt_tag
    opt_tag="$(compute_opt_tag "$opt" "$emit_shared" "$src")"
    local prev_opt
    prev_opt="$(cat "${out}.opt" 2>/dev/null || true)"
    [[ "$prev_opt" == "$opt_tag" ]] || return 1

    # v6: Transitive Mojo import-graph freshness check using content SHA-256 manifests (survives
    # CI cache restores where checkout mtimes reset), with safe fallback to mtime scan on error.
    if [[ "${FLINT_NAIVE_FRESHNESS:-0}" != "1" ]] && command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_import_graph.py" ]]; then
        local ig_args=(
            "${ROOT}/tools/flint_import_graph.py"
            "is-fresh"
            "--entry" "$src"
            "--out" "$out"
            "--exclude-build-stamp"
            "-I" "${ROOT}/src"
        )
        if [[ "$extra_inc" == "__DEFAULT_TESTS__" ]]; then
            ig_args+=("-I" "${ROOT}/tests")
        elif [[ -n "$extra_inc" && -d "$extra_inc" ]]; then
            ig_args+=("-I" "$extra_inc")
        fi
        local extra_d
        for extra_d in ${FLINT_FRESH_EXTRA_INCS:-}; do
            [[ -n "$extra_d" && -d "$extra_d" ]] && ig_args+=("-I" "$extra_d")
        done
        local pkg_dir pkg_kit
        for pkg_dir in "${CALLER_PWD}/.flint/packages" "${ROOT}/.flint/packages"; do
            if [[ -d "$pkg_dir" ]]; then
                ig_args+=("-I" "$pkg_dir")
                for pkg_kit in "$pkg_dir"/*/src; do
                    [[ -d "$pkg_kit" ]] && ig_args+=("-I" "$pkg_kit")
                done
            fi
        done
        local ig_rc=0
        python3 "${ig_args[@]}" >/dev/null 2>&1 || ig_rc=$?
        if [[ "$ig_rc" -eq 0 ]]; then
            return 0
        elif [[ "$ig_rc" -eq 1 ]]; then
            return 1
        fi
        # Exit code >= 2 indicates parse/resolution error: fall through to conservative scan.
    fi

    [[ "$src" -nt "$out" ]] && return 1

    local hit
    hit="$(find "${ROOT}/src" -name '*.mojo' ! -name 'build_stamp.mojo' -newer "$out" -print -quit 2>/dev/null || true)"
    [[ -n "$hit" ]] && return 1
    if [[ "$extra_inc" == "__DEFAULT_TESTS__" && "$src" == "${ROOT}/tests/"* ]]; then
        hit="$(find "${ROOT}/tests" -name '*.mojo' -newer "$out" -print -quit 2>/dev/null || true)"
        [[ -n "$hit" ]] && return 1
    elif [[ -n "$extra_inc" && "$extra_inc" != "__DEFAULT_TESTS__" && -d "$extra_inc" ]]; then
        hit="$(find "$extra_inc" -name '*.mojo' -newer "$out" -print -quit 2>/dev/null || true)"
        [[ -n "$hit" ]] && return 1
    fi
    # Mojo also resolves local imports beside the example entry point.
    if [[ "$src" == "${ROOT}/examples/"* ]]; then
        hit="$(find "$(dirname "$src")" \( -name '*.mojo' -o -type d \) -newer "$out" -print -quit)"
        [[ -n "$hit" ]] && return 1
    fi
    # Check installed `.flint/packages` (flint-lock.toml / flint pkg) mtimes so package updates trigger rebuilds.
    local pkg_dir
    for pkg_dir in "${CALLER_PWD}/.flint/packages" "${ROOT}/.flint/packages"; do
        if [[ -d "$pkg_dir" ]]; then
            hit="$(find "$pkg_dir" -name '*.mojo' -newer "$out" -print -quit 2>/dev/null || true)"
            [[ -n "$hit" ]] && return 1
        fi
    done
    return 0
}

_compute_flint_build_stamp() {
    # Computes canonical "<commit>[+dirty] mojo <version>" purely from git + mojo
    # without needing `src/flint/core/build_stamp.mojo` to exist at compile time.
    local commit="dev"
    if git -C "$ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
        commit="$(git -C "$ROOT" rev-parse --short HEAD)"
        if [[ "${FLINT_STAMP_DIRTY:-0}" == "1" && -n "$(git -C "$ROOT" status --porcelain 2>/dev/null || true)" ]]; then
            commit="${commit}+dirty"
        fi
    fi
    local mojo_ver="${MOJO_VER_CACHED:-}"
    if [[ -z "$mojo_ver" && -n "${MOJO_BIN:-}" ]]; then
        mojo_ver="$("$MOJO_BIN" --version 2>/dev/null | awk '{print $2}' || echo "1.3.0")"
    fi
    [[ -z "$mojo_ver" ]] && mojo_ver="1.3.0"
    printf '%s mojo %s' "$commit" "$mojo_ver"
}

_build_flint_elf_note_obj() {
    # Generates a tiny allocatable ELF SHT_NOTE object containing `.note.flint.stamp`
    # (owner="FLINT", type=0x464C4E54) so the linker emits a PT_NOTE segment readable
    # at runtime via `dl_iterate_phdr` in `flint.core.build_info.read_elf_note_flint_stamp()`.
    local out_obj="$1"
    [[ "$(uname -s 2>/dev/null || echo Linux)" == "Linux" ]] || return 1
    [[ "${FLINT_EMBED_ELF_NOTE:-1}" != "0" ]] || return 1
    command -v as >/dev/null 2>&1 || return 1
    local stamp="$2"
    local desc_len=$(( ${#stamp} + 1 ))
    local asm_file="${out_obj}.s"
    cat > "$asm_file" <<EOF
.section .note.flint.stamp,"a",@note
.p2align 2
.long 6
.long ${desc_len}
.long 0x464C4E54
.asciz "FLINT"
.p2align 2
.asciz "${stamp}"
.p2align 2
EOF
    if as -o "$out_obj" "$asm_file" >/dev/null 2>&1; then
        rm -f "$asm_file"
        return 0
    fi
    rm -f "$asm_file" "$out_obj"
    return 1
}

_build_flint_pe_stamp_obj() {
    # Generates a COFF `.flntstmp` section object on Windows/MinGW for `read_pe_flint_stamp()`.
    local out_obj="$1"
    [[ "${FLINT_EMBED_ELF_NOTE:-1}" != "0" ]] || return 1
    command -v as >/dev/null 2>&1 || return 1
    local stamp="$2"
    local asm_file="${out_obj}.s"
    cat > "$asm_file" <<EOF
.section .flntstmp,"dr"
.asciz "${stamp}"
EOF
    if as -o "$out_obj" "$asm_file" >/dev/null 2>&1; then
        rm -f "$asm_file"
        return 0
    fi
    rm -f "$asm_file" "$out_obj"
    return 1
}

compile_mojo() {
    local emit_shared=0
    local skip_fresh=0
    local diag_log=""
    local pre_incs=()
    local post_incs=()
    local link_sos=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --shared) emit_shared=1; shift ;;
            --no-fresh) skip_fresh=1; shift ;;
            --diag-log) diag_log="${2:-}"; shift 2 ;;
            --pre-inc) pre_incs+=("${2:-}"); shift 2 ;;
            --inc) post_incs+=("${2:-}"); shift 2 ;;
            --link-so) link_sos+=("${2:-}"); shift 2 ;;
            --) shift; break ;;
            *) break ;;
        esac
    done
    local src="$1"
    local out="$2"
    local opt="${3:--O3}"
    local extra_inc="${4-__DEFAULT_TESTS__}"
    if [[ "$skip_fresh" -eq 0 ]]; then
        local fresh_extra=""
        local fi_inc
        for fi_inc in "${pre_incs[@]}" "${post_incs[@]}"; do
            [[ -n "$fi_inc" && -d "$fi_inc" ]] && fresh_extra="${fresh_extra:+${fresh_extra} }${fi_inc}"
        done
        if FLINT_FRESH_EXTRA_INCS="$fresh_extra" is_binary_fresh "$src" "$out" "$extra_inc" "$opt" "$emit_shared"; then
            echo "[Flint] Up-to-date: ${out#${ROOT}/}"
            return 0
        fi
    fi
    local out_dir
    out_dir="$(dirname "$out")"
    mkdir -p "$out_dir"
    local stage_dir
    stage_dir="$(mktemp -d "${out_dir}/.flint-link-$(basename "$out")-XXXXXX")"
    local tmp="${stage_dir}/$(basename "$out")"
    local emit_args=()
    if [[ "$emit_shared" -eq 1 ]]; then
        emit_args=("--emit" "shared-lib")
    fi
    local fp_args=()
    if [[ "${FLINT_DETERMINISTIC_FP:-1}" != "0" ]]; then
        fp_args=("--fp-mode" "contract=off")
    fi
    local werror_args=()
    if [[ "${FLINT_WERROR:-1}" != "0" ]]; then
        werror_args=("--Werror")
    fi
    local inc_args=()
    local p_inc
    for p_inc in "${pre_incs[@]}"; do
        [[ -n "$p_inc" ]] && inc_args+=("-I" "$p_inc")
    done
    local use_mojopkg
    use_mojopkg="$(_flint_effective_use_mojopkg)"
    if [[ "$use_mojopkg" == "1" ]]; then
        inc_args+=("-I" "${ROOT}/build/pkgs")
    fi
    inc_args+=("-I" "src")
    if [[ "$extra_inc" == "__DEFAULT_TESTS__" ]]; then
        inc_args+=("-I" "tests")
    elif [[ -n "$extra_inc" ]]; then
        local rel_extra="$extra_inc"
        [[ "$rel_extra" == "${ROOT}/"* ]] && rel_extra="${rel_extra#${ROOT}/}"
        inc_args+=("-I" "$rel_extra")
    fi
    for p_inc in "${post_incs[@]}"; do
        if [[ -n "$p_inc" ]]; then
            local rel_post="$p_inc"
            [[ "$rel_post" == "${ROOT}/"* ]] && rel_post="${rel_post#${ROOT}/}"
            inc_args+=("-I" "$rel_post")
        fi
    done
    # Auto-wire installed pure-Mojo packages (`flint pkg add` / `flint-lock.toml` -> `.flint/packages`)
    # plus per-kit `src/` module include paths for multi-file kits (#036).
    local added_pkg_dirs=""
    local cand_pkg cand_kit_src
    for cand_pkg in "${CALLER_PWD}/.flint/packages" "${ROOT}/.flint/packages"; do
        if [[ -d "$cand_pkg" ]]; then
            local rel_pkg="$cand_pkg"
            [[ "$rel_pkg" == "${ROOT}/"* ]] && rel_pkg="${rel_pkg#${ROOT}/}"
            if [[ ":${added_pkg_dirs}:" != *":${rel_pkg}:"* ]]; then
                inc_args+=("-I" "$rel_pkg")
                added_pkg_dirs="${added_pkg_dirs}:${rel_pkg}"
            fi
            for cand_kit_src in "$cand_pkg"/*/src; do
                if [[ -d "$cand_kit_src" ]]; then
                    local rel_kit="$cand_kit_src"
                    [[ "$rel_kit" == "${ROOT}/"* ]] && rel_kit="${rel_kit#${ROOT}/}"
                    if [[ ":${added_pkg_dirs}:" != *":${rel_kit}:"* ]]; then
                        inc_args+=("-I" "$rel_kit")
                        added_pkg_dirs="${added_pkg_dirs}:${rel_kit}"
                    fi
                fi
            done
        fi
    done
    local build_src="$src"
    if [[ "$emit_shared" -eq 0 && "${FLINT_STRIP_SOURCE_PATHS:-0}" == "1" && "$src" == "${ROOT}/"* ]]; then
        local rel_entry="${src#${ROOT}/}"
        local rel_entry_dir
        rel_entry_dir="$(dirname "$rel_entry")"
        inc_args+=("-I" "$rel_entry_dir")
        local entry_tmp_dir="${stage_dir}/entry"
        mkdir -p "$entry_tmp_dir"
        cp "$src" "${entry_tmp_dir}/$(basename "$src")"
        build_src="${entry_tmp_dir}/$(basename "$src")"
    elif [[ "$build_src" == "${ROOT}/"* ]]; then
        build_src="${build_src#${ROOT}/}"
    fi
    local debug_args=()
    [[ "${FLINT_PACKAGE_LINE_TABLES:-0}" != 1 ]] || debug_args=(-g1)
    if [[ -n "${_flint_player_pin:-}" ]]; then
        debug_args+=(-D "FLINT_EMBEDDED_PLUGIN_PUBKEY=${_flint_player_pin}")
    fi
    local linker_args=()
    if [[ "${FLINT_GC_SECTIONS:-1}" == "1" ]]; then
        linker_args+=("-Xlinker" "$(_flint_gc_linker_flag)")
    fi
    local host_uname
    host_uname="$(uname -s 2>/dev/null || echo Linux)"
    # The Studio project loader enforces the linked revision. Record the
    # pre-build value even if HEAD moves during a long compiler run.
    local build_stamp linked_stamp=""
    build_stamp="$(_compute_flint_build_stamp)"
    local note_obj="${stage_dir}/flint_stamp_note.o"
    if [[ "$host_uname" == "Linux" ]]; then
        if _build_flint_elf_note_obj "$note_obj" "$build_stamp"; then
            linked_stamp="$build_stamp"
            linker_args+=("-Xlinker" "$note_obj")
        fi
    elif [[ "$host_uname" == "Darwin" && "${FLINT_EMBED_ELF_NOTE:-1}" != "0" ]]; then
        local macho_stamp_file="${stage_dir}/flint_stamp.bin"
        printf '%s\0' "$build_stamp" > "$macho_stamp_file"
        linked_stamp="$build_stamp"
        linker_args+=("-Xlinker" "-sectcreate" "-Xlinker" "__DATA" "-Xlinker" "__flint_stamp" "-Xlinker" "$macho_stamp_file")
    elif [[ "$host_uname" == MINGW* || "$host_uname" == MSYS* || "$host_uname" == CYGWIN* ]]; then
        if _build_flint_pe_stamp_obj "$note_obj" "$build_stamp"; then
            linked_stamp="$build_stamp"
            linker_args+=("-Xlinker" "$note_obj")
        fi
    fi
    local lso
    for lso in "${link_sos[@]}"; do
        if [[ -n "$lso" && -s "$lso" ]]; then
            local lso_dir lso_base lso_stem
            lso_dir="$(cd "$(dirname "$lso")" && pwd)"
            lso_base="$(basename "$lso")"
            if [[ "$lso_base" == lib*.so ]]; then
                lso_stem="${lso_base#lib}"
                lso_stem="${lso_stem%.so}"
                linker_args+=("-Xlinker" "-L${lso_dir}" "-Xlinker" "-l${lso_stem}" "-Xlinker" "-rpath" "-Xlinker" "${lso_dir}" "-Xlinker" "-rpath" "-Xlinker" '$ORIGIN')
            elif [[ "$lso_base" == lib*.dylib ]]; then
                lso_stem="${lso_base#lib}"
                lso_stem="${lso_stem%.dylib}"
                linker_args+=("-Xlinker" "-L${lso_dir}" "-Xlinker" "-l${lso_stem}" "-Xlinker" "-rpath" "-Xlinker" "${lso_dir}")
            else
                linker_args+=("-Xlinker" "$lso" "-Xlinker" "-rpath" "-Xlinker" "${lso_dir}")
            fi
        fi
    done
    local build_rc=0
    if [[ -n "$diag_log" ]]; then
        "$MOJO_BIN" build "$build_src" ${debug_args[@]+"${debug_args[@]}"} ${emit_args[@]+"${emit_args[@]}"} -o "$tmp" "${inc_args[@]}" "$opt" ${fp_args[@]+"${fp_args[@]}"} ${werror_args[@]+"${werror_args[@]}"} ${linker_args[@]+"${linker_args[@]}"} 2>"$diag_log" || build_rc=$?
    else
        "$MOJO_BIN" build "$build_src" ${debug_args[@]+"${debug_args[@]}"} ${emit_args[@]+"${emit_args[@]}"} -o "$tmp" "${inc_args[@]}" "$opt" ${fp_args[@]+"${fp_args[@]}"} ${werror_args[@]+"${werror_args[@]}"} ${linker_args[@]+"${linker_args[@]}"} || build_rc=$?
    fi
    if [[ "$build_rc" -ne 0 ]]; then
        rm -rf "$stage_dir"
        return 1  # also when called from an `if`, where `set -e` does not stop us
    fi
    if [[ "$emit_shared" -eq 1 ]]; then
        chmod 0755 "$tmp"
    else
        chmod +x "$tmp"
    fi
    local opt_tmp="${stage_dir}/$(basename "$out").opt"
    local opt_tag
    opt_tag="$(FLINT_USE_MOJOPKG="$use_mojopkg" compute_opt_tag "$opt" "$emit_shared" "$src")"
    printf '%s\n' "$opt_tag" > "$opt_tmp"
    mv -f "$tmp" "$out"
    mv -f "$opt_tmp" "${out}.opt"
    rm -rf "$stage_dir"
    # A live sketch's .next.so is renamed immediately after compilation. Its
    # temporary wrapper and dependencies cannot be reused for a later build.
    if [[ "$skip_fresh" == 1 ]]; then
        return 0
    fi
    if [[ "${FLINT_NAIVE_FRESHNESS:-0}" != "1" ]] && command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_import_graph.py" ]]; then
        local wm_args=(
            "${ROOT}/tools/flint_import_graph.py"
            "write-manifest"
            "--entry" "$src"
            "--out" "$out"
            "--exclude-build-stamp"
            "-I" "${ROOT}/src"
        )
        if [[ "$extra_inc" == "__DEFAULT_TESTS__" ]]; then
            wm_args+=("-I" "${ROOT}/tests")
        elif [[ -n "$extra_inc" && -d "$extra_inc" ]]; then
            wm_args+=("-I" "$extra_inc")
        fi
        if [[ -n "$linked_stamp" && ( "$src" == examples/studio/main.mojo || "$src" == "${ROOT}/examples/studio/main.mojo" ) ]]; then
            local studio_commit="${linked_stamp%% *}"
            wm_args+=("--linked-commit" "${studio_commit%+dirty}")
        fi
        local wm_extra
        for wm_extra in "${pre_incs[@]}" "${post_incs[@]}"; do
            [[ -n "$wm_extra" && -d "$wm_extra" ]] && wm_args+=("-I" "$wm_extra")
        done
        local wm_pkg wm_kit
        for wm_pkg in "${CALLER_PWD}/.flint/packages" "${ROOT}/.flint/packages"; do
            if [[ -d "$wm_pkg" ]]; then
                wm_args+=("-I" "$wm_pkg")
                for wm_kit in "$wm_pkg"/*/src; do
                    [[ -d "$wm_kit" ]] && wm_args+=("-I" "$wm_kit")
                done
            fi
        done
        python3 "${wm_args[@]}" >/dev/null 2>&1 || true
    fi
}

# Layered `.mojoc`/`.mojopkg` precompilation cache (`bash tools/flint.sh pkg-cache`).
# Validate individual subsystem artifacts independently of the top-level
# package used for compiling applications (see _flint_has_mojopkgs).
_flint_pkg_cache_layer_fresh() {
    # SHA-256 freshness check using `flint_import_graph.compute_layer_closures_batch`.
    local pkg_root="$1"
    local layer="$2"
    local mojo_ver="$3"
    local art_path="$4"
    [[ -s "$art_path" && -s "${pkg_root}/manifest.json" ]] || return 1
    command -v python3 >/dev/null 2>&1 || return 1
    python3 - "$ROOT" "$pkg_root" "$layer" "$mojo_ver" "$art_path" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
pkg_root = pathlib.Path(sys.argv[2])
layer = sys.argv[3]
mojo_ver = sys.argv[4]
art_path = pathlib.Path(sys.argv[5])
sys.path.insert(0, str(root / "tools"))
import flint_import_graph

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

try:
    manifest = json.loads((pkg_root / "manifest.json").read_text(encoding="utf-8"))
except Exception:
    sys.exit(1)
if manifest.get("manifest_version") != 4 or manifest.get("mojo_version") != mojo_ver:
    sys.exit(1)
rec = (manifest.get("layers") or {}).get(f"flint/{layer}")
if not isinstance(rec, dict):
    sys.exit(1)
exp_art = str(rec.get("sha256", "")).strip().lower()
exp_src = str(rec.get("source_sha256", "")).strip().lower()
if len(exp_art) != 64 or len(exp_src) != 64:
    sys.exit(1)
if sha256_file(art_path) != exp_art:
    sys.exit(1)
batch = flint_import_graph.compute_layer_closures_batch(root, [layer], exclude_build_stamp=True)
rec = batch.get(layer) or {}
actual_src = str(rec.get("exact_source_sha256") or rec.get("source_sha256") or "")
if actual_src != exp_src:
    sys.exit(1)
sys.exit(0)
PY
}

cmd_pkg_cache() {
    resolve_mojo
    local pkg_root="${ROOT}/build/pkgs"
    local ns_root="${pkg_root}/flint"
    local stage_root="${pkg_root}/.stage"
    local layers=()
    local clean_first=0
    local verify_only=0
    local strict_mode="${FLINT_PKG_CACHE_STRICT:-0}"

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --clean) clean_first=1; shift ;;
            --verify) verify_only=1; shift ;;
            --strict) strict_mode=1; shift ;;
            -h|--help)
                echo "Usage: bash tools/flint.sh pkg-cache [core|assets|physics|audio|render|studio ...] [--clean] [--verify] [--strict]"
                echo "  Precompiles layered Flint subsystem packages into build/pkgs/flint/*.mojoc (+ *.mojopkg symlinks)."
                echo "  --verify: Fail closed (exit 1) if any requested layer cache is missing, empty, or fails closure SHA-256 check."
                echo "  --strict: Fail closed (exit 1) if any layer falls back to source mode during precompilation."
                return 0
                ;;
            *) layers+=("$1"); shift ;;
        esac
    done
    if [[ "${#layers[@]}" -eq 0 ]]; then
        layers=(core assets physics audio render studio)
    fi
    if [[ "$verify_only" -eq 1 ]]; then
        if [[ ! -d "$ns_root" ]]; then
            echo "[Flint PkgCache] ERROR: --verify failed: package cache directory '${ns_root#${ROOT}/}' does not exist." >&2
            return 1
        fi
    else
        if [[ "$clean_first" -eq 1 ]]; then
            rm -rf "$pkg_root"
        fi
        mkdir -p "$pkg_root" "$ns_root" "$stage_root"
        # Older caches created a source package here that shadows both src/flint
        # and a sibling flint.mojoc. Remove only our own generated marker.
        if [[ -f "${ns_root}/__init__.mojo" ]] && [[ "$(cat "${ns_root}/__init__.mojo")" == '"""Flint precompiled subsystem namespace package."""' ]]; then
            rm -f "${ns_root}/__init__.mojo"
        fi
    fi

    local mojo_sub="precompile"
    local ext="mojoc"
    local package_flags=(--namespace flint --Werror)
    if ! "$MOJO_BIN" precompile --help >/dev/null 2>&1; then
        if "$MOJO_BIN" package --help >/dev/null 2>&1; then
            mojo_sub="package"
            ext="mojopkg"
            package_flags=(--Werror)
        else
            echo "[Flint PkgCache] ERROR: Installed mojo binary supports neither 'precompile' nor 'package'." >&2
            return 1
        fi
    fi

    local mojo_ver
    mojo_ver="$("$MOJO_BIN" --version 2>/dev/null | head -n 1 || echo "unknown")"

    # Single shared ImportGraphResolver pass computing all requested layer closures & SHA-256 digests (#027, #107).
    local batch_json=""
    local batch_tmp=""
    if command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_import_graph.py" ]]; then
        mkdir -p "${ROOT}/build"
        batch_tmp="$(mktemp "${ROOT}/build/.flint-layer-batch-XXXXXX.json")"
        python3 "${ROOT}/tools/flint_import_graph.py" layer-closures-sha256 \
            --root "$ROOT" --layers "${layers[@]}" --json > "$batch_tmp" 2>/dev/null || rm -f "$batch_tmp"
        if [[ -s "$batch_tmp" ]]; then
            batch_json="$batch_tmp"
        fi
    fi

    local built=0 skipped=0 failed=0 verified=0
    local layer

    if [[ "$verify_only" -eq 1 ]]; then
        for layer in "${layers[@]}"; do
            local src_dir="${ROOT}/src/flint/${layer}"
            if [[ ! -d "$src_dir" ]]; then
                echo "[Flint PkgCache] ERROR: unknown layer '${layer}' (${src_dir} missing)." >&2
                failed=$((failed + 1))
                continue
            fi
            local out_pkg="${ns_root}/${layer}.${ext}"
            local out_alias="${ns_root}/${layer}.mojopkg"
            local found_pkg=""
            if [[ -s "$out_pkg" ]]; then
                found_pkg="$out_pkg"
            elif [[ -s "$out_alias" ]]; then
                found_pkg="$out_alias"
            fi
            if [[ -z "$found_pkg" ]]; then
                echo "[Flint PkgCache] [MISS]  flint/${layer} (${out_pkg#${ROOT}/})" >&2
                failed=$((failed + 1))
                continue
            fi
            verified=$((verified + 1))
            echo "[Flint PkgCache] [OK]    flint/${layer} -> ${found_pkg#${ROOT}/} ($(stat -c%s "$found_pkg" 2>/dev/null || stat -f%z "$found_pkg" 2>/dev/null || echo 0) bytes)"
        done
        if [[ "$failed" -ne 0 || "$verified" -eq 0 ]]; then
            rm -f "$batch_tmp"
            echo "[Flint PkgCache] ERROR: --verify failed closed (verified=${verified}, failed=${failed}; refusing silent source-mode fallback)." >&2
            return 1
        fi
        if [[ ! -s "${pkg_root}/manifest.json" ]]; then
            rm -f "$batch_tmp"
            echo "[Flint PkgCache] ERROR: --verify failed closed (${pkg_root#${ROOT}/}/manifest.json missing)." >&2
            return 1
        fi
        if command -v python3 >/dev/null 2>&1; then
            if ! python3 - "$ROOT" "$pkg_root" "$mojo_ver" "$strict_mode" "${batch_json:-}" "${layers[@]}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
pkg_root = pathlib.Path(sys.argv[2])
mojo_ver = sys.argv[3]
strict = sys.argv[4] == "1"
batch_path = sys.argv[5]
layers = sys.argv[6:]
sys.path.insert(0, str(root / "tools"))
import flint_import_graph

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

if batch_path and pathlib.Path(batch_path).is_file():
    batch_layers = (json.loads(pathlib.Path(batch_path).read_text(encoding="utf-8")).get("layers") or {})
else:
    batch_layers = flint_import_graph.compute_layer_closures_batch(root, layers, exclude_build_stamp=True)

manifest_path = pkg_root / "manifest.json"
try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
except Exception as err:
    sys.stderr.write(f"[Flint PkgCache] ERROR: corrupt manifest.json: {err}\n")
    sys.exit(1)

if strict and manifest.get("manifest_version") != 4:
    sys.exit("[Flint PkgCache] Rebuild the package cache for the current namespace format.")
if strict and manifest.get("mojo_version") != mojo_ver:
    sys.stderr.write(
        f"[Flint PkgCache] ERROR: manifest mojo_version mismatch ({manifest.get('mojo_version')!r} != {mojo_ver!r}).\n"
    )
    sys.exit(1)

entry_map = manifest.get("layers") or {}
for layer in layers:
    key = f"flint/{layer}"
    rec = entry_map.get(key)
    if not isinstance(rec, dict):
        sys.stderr.write(f"[Flint PkgCache] ERROR: manifest missing entry for {key}.\n")
        sys.exit(1)
    rel_file = rec.get("file", "")
    art_path = pkg_root / rel_file
    if not art_path.is_file() or art_path.stat().st_size <= 0:
        sys.stderr.write(f"[Flint PkgCache] ERROR: artifact missing/empty for {key}: {art_path}\n")
        sys.exit(1)
    expected_sha = str(rec.get("sha256", "")).strip().lower()
    if len(expected_sha) != 64:
        sys.stderr.write(f"[Flint PkgCache] ERROR: manifest missing valid SHA-256 digest for {key}.\n")
        sys.exit(1)
    actual_sha = sha256_file(art_path)
    if actual_sha != expected_sha:
        sys.stderr.write(
            f"[Flint PkgCache] ERROR: SHA-256 mismatch for {key} ({actual_sha[:12]} != {expected_sha[:12]}).\n"
        )
        sys.exit(1)
    expected_src_sha = str(rec.get("source_sha256", "")).strip().lower()
    if expected_src_sha:
        bl = batch_layers.get(layer) or {}
        actual_src_sha = str(bl.get("exact_source_sha256") or bl.get("source_sha256") or "")
        if actual_src_sha != expected_src_sha:
            sys.stderr.write(
                f"[Flint PkgCache] ERROR: source tree SHA-256 mismatch for {key} ({actual_src_sha[:12]} != {expected_src_sha[:12]}).\n"
            )
            sys.exit(1)
    elif strict:
        sys.stderr.write(f"[Flint PkgCache] ERROR: --strict requires source_sha256 in manifest for {key}.\n")
        sys.exit(1)
    print(f"[Flint PkgCache] [SHA256 OK] {key} art={actual_sha[:12]} src={expected_src_sha[:12]}")
PY
            then
                rm -f "$batch_tmp"
                return 1
            fi
        fi
        rm -f "$batch_tmp"
        echo "[Flint PkgCache] Verified ${verified}/${#layers[@]} precompiled layers cleanly (SHA-256 closure verified)."
        return 0
    fi

    # Determine stale vs up-to-date layers in ONE pass using the precomputed batch closure digests.
    local stale_layers=()
    local fresh_set=""
    if [[ "${FLINT_FORCE_BUILD:-0}" != "1" && -s "${pkg_root}/manifest.json" && -n "$batch_json" ]] && command -v python3 >/dev/null 2>&1; then
        fresh_set="$(python3 - "$pkg_root" "$mojo_ver" "$ext" "$batch_json" "${layers[@]}" <<'PY'
import hashlib, json, pathlib, sys
pkg_root = pathlib.Path(sys.argv[1])
mojo_ver = sys.argv[2]
ext = sys.argv[3]
batch_layers = (json.loads(pathlib.Path(sys.argv[4]).read_text(encoding="utf-8")).get("layers") or {})
layers = sys.argv[5:]
try:
    manifest = json.loads((pkg_root / "manifest.json").read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)
if manifest.get("manifest_version") != 4 or manifest.get("mojo_version") != mojo_ver:
    sys.exit(0)
entry_map = manifest.get("layers") or {}
def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
fresh = []
for layer in layers:
    art = pkg_root / "flint" / f"{layer}.{ext}"
    rec = entry_map.get(f"flint/{layer}")
    if not isinstance(rec, dict) or not art.is_file() or art.stat().st_size <= 0:
        continue
    exp_art = str(rec.get("sha256", "")).strip().lower()
    exp_src = str(rec.get("source_sha256", "")).strip().lower()
    bl = batch_layers.get(layer) or {}
    cur_src = str(bl.get("exact_source_sha256") or bl.get("source_sha256") or "")
    if len(exp_art) == 64 and len(exp_src) == 64 and cur_src == exp_src and sha256_file(art) == exp_art:
        fresh.append(layer)
print(" ".join(fresh))
PY
)"
    fi

    for layer in "${layers[@]}"; do
        local src_dir="${ROOT}/src/flint/${layer}"
        if [[ ! -d "$src_dir" ]]; then
            if [[ "$strict_mode" -eq 1 ]]; then
                echo "[Flint PkgCache] ERROR: unknown layer '${layer}' (${src_dir} missing)." >&2
                failed=$((failed + 1))
            else
                echo "[Flint PkgCache] WARN: unknown layer '${layer}' (${src_dir} missing); skipping." >&2
            fi
            continue
        fi
        local out_pkg="${ns_root}/${layer}.${ext}"
        if [[ " ${fresh_set} " == *" ${layer} "* ]]; then
            echo "[Flint PkgCache] Up-to-date (SHA-256 closure): ${out_pkg#${ROOT}/}"
            skipped=$((skipped + 1))
        else
            stale_layers+=("$layer")
        fi
    done

    # Parallelize `mojo precompile` across `FLINT_CI_JOBS` (#107).
    if [[ "${#stale_layers[@]}" -gt 0 ]]; then
        local pkg_jobs="${FLINT_CI_JOBS:-}"
        if [[ -z "$pkg_jobs" ]]; then
            pkg_jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
        fi
        [[ "$pkg_jobs" =~ ^[0-9]+$ && "$pkg_jobs" -ge 1 ]] || pkg_jobs=1
        local status_dir
        status_dir="$(mktemp -d "${stage_root}/.jobs-XXXXXX")"
        local pids=()
        local running=0
        for layer in "${stale_layers[@]}"; do
            (
                local src_dir="${ROOT}/src/flint/${layer}"
                local out_pkg="${ns_root}/${layer}.${ext}"
                local out_alias="${ns_root}/${layer}.mojopkg"
                local lstage="${stage_root}/flint/${layer}"
                rm -rf "$lstage"
                mkdir -p "$lstage"
                local f rel_f
                while IFS= read -r -d '' f; do
                    rel_f="${f#${src_dir}/}"
                    mkdir -p "${lstage}/$(dirname "$rel_f")"
                    ln -sf "$f" "${lstage}/${rel_f}"
                done < <(find "$src_dir" -type f -name '*.mojo' ! -name 'build_stamp.mojo' -print0)
                if [[ ! -e "${lstage}/__init__.mojo" ]]; then
                    printf '"""Flint precompiled %s layer package."""\n' "$layer" > "${lstage}/__init__.mojo"
                fi
                # Mojo derives the module name from the output basename.
                local tmp_pkg="${status_dir}/${layer}.${ext}"
                rm -f "$tmp_pkg"
                echo "[Flint PkgCache] Precompiling layer 'flint/${layer}' -> build/pkgs/flint/${layer}.${ext} ..."
                if "$MOJO_BIN" "$mojo_sub" "$lstage" "${package_flags[@]}" -I "${ROOT}/src" -o "$tmp_pkg" >"${stage_root}/${layer}.log" 2>&1 && [[ -s "$tmp_pkg" ]]; then
                    mv -f "$tmp_pkg" "$out_pkg"
                    if [[ "$ext" != "mojopkg" ]]; then
                        ln -sf "${layer}.${ext}" "$out_alias"
                    fi
                    echo "ok" > "${status_dir}/${layer}.status"
                    echo "[Flint PkgCache] Cached ${out_pkg#${ROOT}/} ($(stat -c%s "$out_pkg" 2>/dev/null || stat -f%z "$out_pkg" 2>/dev/null || echo 0) bytes)"
                else
                    rm -f "$tmp_pkg"
                    echo "fail" > "${status_dir}/${layer}.status"
                    echo "[Flint PkgCache] Note: layer 'flint/${layer}' requires source-mode elaboration (skipped .${ext} cache)."
                fi
            ) &
            pids+=("$!")
            running=$((running + 1))
            if (( running >= pkg_jobs )); then
                wait "${pids[0]}" || true
                pids=("${pids[@]:1}")
                running=$((running - 1))
            fi
        done
        local pid
        for pid in "${pids[@]}"; do
            wait "$pid" || true
        done
        for layer in "${stale_layers[@]}"; do
            if [[ "$(cat "${status_dir}/${layer}.status" 2>/dev/null || echo fail)" == "ok" ]]; then
                built=$((built + 1))
            else
                # Never sign a stale output with the new source digest.
                rm -f "${ns_root}/${layer}.mojoc" "${ns_root}/${layer}.mojopkg"
                echo "[Flint PkgCache] See ${stage_root}/${layer}.log for diagnostics." >&2
                failed=$((failed + 1))
            fi
        done
        rm -rf "$status_dir"
    fi

    if command -v python3 >/dev/null 2>&1; then
        python3 - "$ROOT" "$pkg_root" "$mojo_ver" "${batch_json:-}" "${layers[@]}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
pkg_root = pathlib.Path(sys.argv[2])
ns_root = pkg_root / "flint"
mojo_ver = sys.argv[3]
batch_path = sys.argv[4]
layers = sys.argv[5:]
sys.path.insert(0, str(root / "tools"))
import flint_import_graph

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

if batch_path and pathlib.Path(batch_path).is_file():
    batch_layers = (json.loads(pathlib.Path(batch_path).read_text(encoding="utf-8")).get("layers") or {})
else:
    batch_layers = flint_import_graph.compute_layer_closures_batch(root, layers, exclude_build_stamp=True)

entries = {}
manifest_path = pkg_root / "manifest.json"
if manifest_path.is_file():
    try:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("manifest_version") == 4 and prev.get("mojo_version") == mojo_ver and isinstance(prev.get("layers"), dict):
            entries.update(prev["layers"])
    except Exception:
        pass
for layer in layers:
    entries.pop(f"flint/{layer}", None)
    for ext in ("mojoc", "mojopkg"):
        p = ns_root / f"{layer}.{ext}"
        if p.is_file():
            rec = batch_layers.get(layer) or {}
            entries[f"flint/{layer}"] = {
                "file": f"flint/{p.name}",
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "source_sha256": str(rec.get("exact_source_sha256") or rec.get("source_sha256") or ""),
                "subpkg_source_sha256": str(rec.get("source_sha256", "")),
                "exact_file_count": int(rec.get("exact_file_count", 0)),
                "closure_subpackages": list(rec.get("exact_subpackages") or rec.get("subpackages") or []),
            }
            break
manifest_path.write_text(
    json.dumps({"manifest_version": 4, "mojo_version": mojo_ver, "namespace": "flint", "layers": entries}, indent=2) + "\n",
    encoding="utf-8",
)
PY
    fi
    rm -f "$batch_tmp"
    echo "[Flint PkgCache] Done (built=${built}, up_to_date=${skipped}, source_fallback=${failed})."
    if [[ "$strict_mode" -eq 1 && "$failed" -ne 0 ]]; then
        echo "[Flint PkgCache] ERROR: --strict mode forbids silent source-mode fallback (${failed} layer(s) failed)." >&2
        return 1
    fi
    return 0
}

write_build_stamp() {
    local mojo_bin="$1"
    local check_dirty=0
    if [[ "${FLINT_STAMP_DIRTY:-0}" == "1" ]]; then
        check_dirty=1
    elif [[ "${2:-}" == "--check-dirty" && "${FLINT_GATE_ACTIVE:-0}" != "1" ]]; then
        check_dirty=1
    fi
    local commit="dev"
    local dirty="False"
    if git -C "$ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
        commit="$(git -C "$ROOT" rev-parse --short HEAD)"
        if [[ "$check_dirty" -eq 1 && -n "$(git -C "$ROOT" status --porcelain 2>/dev/null || true)" ]]; then
            dirty="True"
        fi
    fi
    local mojo_ver
    mojo_ver="$("$mojo_bin" --version 2>/dev/null | awk '{print $2}' || echo "1.3.0")"
    if [[ "$dirty" == "True" ]]; then
        export FLINT_BUILD_STAMP="${commit}+dirty mojo ${mojo_ver}"
    else
        export FLINT_BUILD_STAMP="${commit} mojo ${mojo_ver}"
    fi
    # Post-link binary notes (`.note.flint.stamp` / `__DATA,__flint_stamp` / `.flntstmp`)
    # carry the build stamp directly; legacy generated `build_stamp.mojo` emission is retired (#027).
    export FLINT_NO_BUILD_STAMP_MOJO=1
    return 0
}

cmd_sync() {
    bash "${ROOT}/tools/sync_from_deepsong.sh" "$@"
}

_flint_auto_prune_mojo_cache() {
    # Prevent unbounded .mojo_cache growth (can exceed 300+ GiB over time).
    # Controlled via FLINT_MOJO_CACHE_MAX_GB (default 16 GiB; set 0 to disable).
    local max_gb="${FLINT_MOJO_CACHE_MAX_GB:-16}"
    [[ "$max_gb" == "0" ]] && return 0
    if [[ -d "${ROOT}/.pixi/envs/default/share/max/cache/.mojo_cache" ]] && command -v python3 >/dev/null 2>&1; then
        python3 "${ROOT}/tools/flint_cli.py" cache-prune --max-gb "$max_gb" --quiet || true
    fi
}

cmd_build() {
    _flint_auto_prune_mojo_cache
    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    mkdir -p "${ROOT}/build" "${ROOT}/build/v5"
    # Auto-bootstrap layered .mojoc/.mojopkg cache on fresh checkouts when build/pkgs is missing.
    if [[ "${FLINT_USE_MOJOPKG:-1}" == "1" && "${FLINT_AUTO_PKG_CACHE:-1}" != "0" && ! -d "${ROOT}/build/pkgs" ]]; then
        echo "[Flint] Bootstrapping precompiled subsystem cache (build/pkgs)..."
        cmd_pkg_cache || true
    fi

    local target=""
    local jobs="${FLINT_BUILD_JOBS:-1}"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --force|-f) FLINT_FORCE_BUILD=1; shift ;;
            -j|--jobs) jobs="${2:-1}"; shift 2 ;;
            -j*) jobs="${1#-j}"; shift ;;
            *)
                if [[ -z "$target" ]]; then
                    target="$1"
                fi
                shift
                ;;
        esac
    done

    # If invoked inside a scaffolded game repo containing flint.toml and no engine target was given, build that project!
    if [[ -z "$target" && "$CALLER_PWD" != "$ROOT" && -f "${CALLER_PWD}/flint.toml" ]]; then
        local toml_file="${CALLER_PWD}/flint.toml"
        validate_project_flint_version "$toml_file" || return 1
        local proj_name proj_entry toml_werror toml_det_fp eff_werror eff_det_fp
        proj_name="$(read_flint_toml_value "$toml_file" "project" "name" || true)"
        proj_entry="$(read_flint_toml_value "$toml_file" "project" "entry" || true)"
        [[ -z "$proj_name" ]] && proj_name="$(basename "$CALLER_PWD")"
        [[ -z "$proj_entry" ]] && proj_entry="src/main.mojo"
        toml_werror="$(read_flint_toml_value "$toml_file" "engine" "werror" || echo "true")"
        toml_det_fp="$(read_flint_toml_value "$toml_file" "engine" "deterministic_fp" || echo "true")"
        eff_werror="${FLINT_WERROR:-1}"
        eff_det_fp="${FLINT_DETERMINISTIC_FP:-1}"
        [[ "$toml_werror" == "false" ]] && eff_werror="0"
        [[ "$toml_det_fp" == "false" ]] && eff_det_fp="0"
        echo "[Flint] Building ${proj_name} (${proj_entry}) -> ${CALLER_PWD}/build/${proj_name} ..."
        FLINT_WERROR="$eff_werror" FLINT_DETERMINISTIC_FP="$eff_det_fp" \
            compile_mojo "${CALLER_PWD}/${proj_entry}" "${CALLER_PWD}/build/${proj_name}" "-O3" "${CALLER_PWD}/src"
        echo "[Flint] Build complete."
        return 0
    fi

    target="${target:-all}"
    local build_srcs=()
    local build_outs=()
    local build_labels=()

    if [[ "$target" == "all" || "$target" == "spark" ]]; then
        build_srcs+=("${ROOT}/examples/minimal_spark/main.mojo")
        build_outs+=("${ROOT}/build/flint-spark")
        build_labels+=("examples/minimal_spark/main.mojo -> build/flint-spark")
    fi
    if [[ "$target" == "all" || "$target" == "world" ]]; then
        build_srcs+=("${ROOT}/examples/open_world/main.mojo")
        build_outs+=("${ROOT}/build/flint-world")
        build_labels+=("examples/open_world/main.mojo -> build/flint-world")
    fi
    if [[ "$target" == "all" || "$target" == "emberwell" ]]; then
        build_srcs+=("${ROOT}/examples/emberwell/main.mojo")
        build_outs+=("${ROOT}/build/flint-emberwell")
        build_labels+=("examples/emberwell/main.mojo -> build/flint-emberwell")
    fi
    if [[ "$target" == "all" || "$target" == "cinderfall" ]]; then
        if [[ -f "${ROOT}/examples/cinderfall/main.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/cinderfall/main.mojo")
            build_outs+=("${ROOT}/build/flint-cinderfall")
            build_labels+=("examples/cinderfall/main.mojo -> build/flint-cinderfall")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "model" ]]; then
        build_srcs+=("${ROOT}/examples/model/main.mojo")
        build_outs+=("${ROOT}/build/flint-model")
        build_labels+=("examples/model/main.mojo -> build/flint-model")
    fi
    if [[ "$target" == "all" || "$target" == "studio" ]]; then
        if [[ -f "${ROOT}/examples/studio/main.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/studio/main.mojo")
            build_outs+=("${ROOT}/build/flint-studio")
            build_labels+=("examples/studio/main.mojo -> build/flint-studio")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_host" || "$target" == "sketch-host" ]]; then
        if [[ -f "${ROOT}/examples/sketch_host/main.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketch_host/main.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-host")
            build_labels+=("examples/sketch_host/main.mojo -> build/flint-sketch-host")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "cycles" ]]; then
        build_srcs+=("${ROOT}/examples/cycles/main.mojo" "${ROOT}/tests/test_cycles.mojo")
        build_outs+=("${ROOT}/build/flint-cycles" "${ROOT}/build/flint-cycles-test")
        build_labels+=("examples/cycles/main.mojo -> build/flint-cycles" "tests/test_cycles.mojo -> build/flint-cycles-test")
    fi
    if [[ "$target" == "all" || "$target" == "kms" ]]; then
        build_srcs+=("${ROOT}/examples/kms_console/main.mojo")
        build_outs+=("${ROOT}/build/flint-kms")
        build_labels+=("examples/kms_console/main.mojo -> build/flint-kms")
    fi
    if [[ "$target" == "all" || "$target" == "kms3d" ]]; then
        build_srcs+=("${ROOT}/examples/kms_3d/main.mojo")
        build_outs+=("${ROOT}/build/flint-kms3d")
        build_labels+=("examples/kms_3d/main.mojo -> build/flint-kms3d")
    fi
    if [[ "$target" == "all" || "$target" == "pack" ]]; then
        build_srcs+=("${ROOT}/examples/pack_cli/main.mojo")
        build_outs+=("${ROOT}/build/flint-pack")
        build_labels+=("examples/pack_cli/main.mojo -> build/flint-pack")
    fi
    if [[ "$target" == "all" || "$target" == "relay" ]]; then
        if [[ -f "${ROOT}/examples/relay/main.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/relay/main.mojo")
            build_outs+=("${ROOT}/build/flint-relay")
            build_labels+=("examples/relay/main.mojo -> build/flint-relay")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_01" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/01_hello_stage.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/01_hello_stage.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-01")
            build_labels+=("examples/sketches/01_hello_stage.mojo -> build/flint-sketch-01")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_02" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/02_landscape_arch.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/02_landscape_arch.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-02")
            build_labels+=("examples/sketches/02_landscape_arch.mojo -> build/flint-sketch-02")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_03" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/03_procedural_materials.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/03_procedural_materials.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-03")
            build_labels+=("examples/sketches/03_procedural_materials.mojo -> build/flint-sketch-03")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_04" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/04_neon_rain_alley.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/04_neon_rain_alley.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-04")
            build_labels+=("examples/sketches/04_neon_rain_alley.mojo -> build/flint-sketch-04")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_05" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/05_crystal_cavern.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/05_crystal_cavern.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-05")
            build_labels+=("examples/sketches/05_crystal_cavern.mojo -> build/flint-sketch-05")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_06" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/06_toon_island_diorama.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/06_toon_island_diorama.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-06")
            build_labels+=("examples/sketches/06_toon_island_diorama.mojo -> build/flint-sketch-06")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_07" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/07_surface_shader_gallery.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/07_surface_shader_gallery.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-07")
            build_labels+=("examples/sketches/07_surface_shader_gallery.mojo -> build/flint-sketch-07")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "sketch_09" || "$target" == "sketches" ]]; then
        if [[ -f "${ROOT}/examples/sketches/09_living_worlds.mojo" ]]; then
            build_srcs+=("${ROOT}/examples/sketches/09_living_worlds.mojo")
            build_outs+=("${ROOT}/build/flint-sketch-09")
            build_labels+=("examples/sketches/09_living_worlds.mojo -> build/flint-sketch-09")
        fi
    fi
    if [[ "$target" == "all" || "$target" == "test" || "$target" == "unit" ]]; then
        build_srcs+=(
            "${ROOT}/tests/test_flint.mojo"
            "${ROOT}/tests/test_embedded_ide.mojo"
            "${ROOT}/tests/test_hygiene_and_cooker.mojo"
            "${ROOT}/tests/test_flint_v6_quick_wins.mojo"
            "${ROOT}/tests/test_flint_v6_build_dx_ci.mojo"
            "${ROOT}/tests/test_flint_v6_render_spine.mojo"
            "${ROOT}/tests/test_flint_v6_core_ecs_wasm.mojo"
            "${ROOT}/tests/test_flint_v6_wasm_jit.mojo"
            "${ROOT}/tests/test_wasm_jit_metering.mojo"
            "${ROOT}/tests/test_wasm_jit_rows.mojo"
            "${ROOT}/tests/test_arm64_sign.mojo"
            "${ROOT}/tests/test_jit_linux.mojo"
            "${ROOT}/tests/test_particle_prediction.mojo"
            "${ROOT}/tests/test_flint_v6_v34_vertical_slice.mojo"
            "${ROOT}/tests/test_flint_v6_w2_platforms_webgpu.mojo"
            "${ROOT}/tests/test_flint_v6_w2_studio_ui_i18n.mojo"
            "${ROOT}/tests/test_flint_v6_w2_content_cad_ml.mojo"
            "${ROOT}/tests/test_flint_v6_w2_physics_rl_ai.mojo"
            "${ROOT}/tests/test_flint_v6_w2_character_anim.mojo"
            "${ROOT}/tests/test_flint_v6_w3_audio_voip_synth.mojo"
            "${ROOT}/tests/test_flint_v6_w3_worlds_3dtiles.mojo"
            "${ROOT}/tests/test_flint_v6_w3_netcode_crossplay.mojo"
            "${ROOT}/tests/test_flint_v6_w1_render_vfx.mojo"
            "${ROOT}/tests/test_flint_v6_w4_assets_proc_media.mojo"
            "${ROOT}/tests/test_flint_v6_w5_net_gameplay_ui.mojo"
            "${ROOT}/tests/test_flint_v11g_studio_hardening.mojo"
            "${ROOT}/tests/test_flint_v11g_media_and_ui.mojo"
            "${ROOT}/tests/test_flint_v24_scan_to_cad.mojo"
            "${ROOT}/tests/test_flint_v24_arch_studio.mojo"
            "${ROOT}/tests/test_flint_v24_char_studio.mojo"
            "${ROOT}/tests/test_flint_v24_anime_motion.mojo"
        )
        build_outs+=(
            "${ROOT}/build/flint-test"
            "${ROOT}/build/flint-embedded-ide-test"
            "${ROOT}/build/flint-hygiene-cooker-test"
            "${ROOT}/build/flint-v6-quick-wins-test"
            "${ROOT}/build/flint-v6-build-dx-ci-test"
            "${ROOT}/build/flint-v6-render-spine-test"
            "${ROOT}/build/flint-v6-core-ecs-wasm-test"
            "${ROOT}/build/flint-v6-wasm-jit-test"
            "${ROOT}/build/flint-wasm-jit-metering-test"
            "${ROOT}/build/flint-wasm-jit-rows-test"
            "${ROOT}/build/flint-arm64-sign-test"
            "${ROOT}/build/flint-jit-linux-test"
            "${ROOT}/build/flint-particle-prediction-test"
            "${ROOT}/build/flint-v6-v34-vertical-slice-test"
            "${ROOT}/build/flint-v6-w2-platforms-webgpu-test"
            "${ROOT}/build/flint-v6-w2-studio-ui-i18n-test"
            "${ROOT}/build/flint-v6-w2-content-cad-ml-test"
            "${ROOT}/build/flint-v6-w2-physics-rl-ai-test"
            "${ROOT}/build/flint-v6-w2-character-anim-test"
            "${ROOT}/build/flint-v6-w3-audio-voip-synth-test"
            "${ROOT}/build/flint-v6-w3-worlds-3dtiles-test"
            "${ROOT}/build/flint-v6-w3-netcode-crossplay-test"
            "${ROOT}/build/flint-v6-w1-render-vfx-test"
            "${ROOT}/build/flint-v6-w4-assets-proc-media-test"
            "${ROOT}/build/flint-v6-w5-net-gameplay-ui-test"
            "${ROOT}/build/flint-v11g-studio-hardening-test"
            "${ROOT}/build/flint-v11g-media-and-ui-test"
            "${ROOT}/build/flint-v24-scan-to-cad-test"
            "${ROOT}/build/flint-v24-arch-studio-test"
            "${ROOT}/build/flint-v24-char-studio-test"
            "${ROOT}/build/flint-v24-anime-motion-test"
        )
        build_labels+=(
            "tests/test_flint.mojo -> build/flint-test"
            "tests/test_embedded_ide.mojo -> build/flint-embedded-ide-test"
            "tests/test_hygiene_and_cooker.mojo -> build/flint-hygiene-cooker-test"
            "tests/test_flint_v6_quick_wins.mojo -> build/flint-v6-quick-wins-test"
            "tests/test_flint_v6_build_dx_ci.mojo -> build/flint-v6-build-dx-ci-test"
            "tests/test_flint_v6_render_spine.mojo -> build/flint-v6-render-spine-test"
            "tests/test_flint_v6_core_ecs_wasm.mojo -> build/flint-v6-core-ecs-wasm-test"
            "tests/test_flint_v6_wasm_jit.mojo -> build/flint-v6-wasm-jit-test"
            "tests/test_wasm_jit_metering.mojo -> build/flint-wasm-jit-metering-test"
            "tests/test_wasm_jit_rows.mojo -> build/flint-wasm-jit-rows-test"
            "tests/test_arm64_sign.mojo -> build/flint-arm64-sign-test"
            "tests/test_jit_linux.mojo -> build/flint-jit-linux-test"
            "tests/test_particle_prediction.mojo -> build/flint-particle-prediction-test"
            "tests/test_flint_v6_v34_vertical_slice.mojo -> build/flint-v6-v34-vertical-slice-test"
            "tests/test_flint_v6_w2_platforms_webgpu.mojo -> build/flint-v6-w2-platforms-webgpu-test"
            "tests/test_flint_v6_w2_studio_ui_i18n.mojo -> build/flint-v6-w2-studio-ui-i18n-test"
            "tests/test_flint_v6_w2_content_cad_ml.mojo -> build/flint-v6-w2-content-cad-ml-test"
            "tests/test_flint_v6_w2_physics_rl_ai.mojo -> build/flint-v6-w2-physics-rl-ai-test"
            "tests/test_flint_v6_w2_character_anim.mojo -> build/flint-v6-w2-character-anim-test"
            "tests/test_flint_v6_w3_audio_voip_synth.mojo -> build/flint-v6-w3-audio-voip-synth-test"
            "tests/test_flint_v6_w3_worlds_3dtiles.mojo -> build/flint-v6-w3-worlds-3dtiles-test"
            "tests/test_flint_v6_w3_netcode_crossplay.mojo -> build/flint-v6-w3-netcode-crossplay-test"
            "tests/test_flint_v6_w1_render_vfx.mojo -> build/flint-v6-w1-render-vfx-test"
            "tests/test_flint_v6_w4_assets_proc_media.mojo -> build/flint-v6-w4-assets-proc-media-test"
            "tests/test_flint_v6_w5_net_gameplay_ui.mojo -> build/flint-v6-w5-net-gameplay-ui-test"
            "tests/test_flint_v11g_studio_hardening.mojo -> build/flint-v11g-studio-hardening-test"
            "tests/test_flint_v11g_media_and_ui.mojo -> build/flint-v11g-media-and-ui-test"
            "tests/test_flint_v24_scan_to_cad.mojo -> build/flint-v24-scan-to-cad-test"
            "tests/test_flint_v24_arch_studio.mojo -> build/flint-v24-arch-studio-test"
            "tests/test_flint_v24_char_studio.mojo -> build/flint-v24-char-studio-test"
            "tests/test_flint_v24_anime_motion.mojo -> build/flint-v24-anime-motion-test"
        )
    fi
    if [[ "$target" == "all" || "$target" == "test" || "$target" == "unit" || "$target" == "cad-v6" ]]; then
        build_srcs+=(
            "${ROOT}/tests/test_flint_v6_predicates_topo.mojo"
            "${ROOT}/tests/test_flint_v6_nurbs_ssi.mojo"
            "${ROOT}/tests/test_flint_v6_fillet_shell.mojo"
            "${ROOT}/tests/test_flint_v6_gcs_ap242_gpu.mojo"
            "${ROOT}/tests/test_flint_v6_boolean_unified.mojo"
            "${ROOT}/tests/test_flint_v6_feature_tree.mojo"
            "${ROOT}/tests/test_flint_v6_hlr_shapefix_step.mojo"
            "${ROOT}/tests/test_flint_v6_cli_mcp.mojo"
            "${ROOT}/tests/test_flint_cadfit_gpu.mojo"
            "${ROOT}/tests/test_flint_car_fillet_font.mojo"
            "${ROOT}/tests/test_flint_car_1100_render.mojo"
            "${ROOT}/tests/test_flint_sheet_metal_3mf.mojo"
            "${ROOT}/tests/test_flint_joints_pdf_svg.mojo"
            "${ROOT}/tests/test_flint_polybrush_gpu.mojo"
            "${ROOT}/tests/test_flint_mesh2hair_gpu.mojo"
            "${ROOT}/tests/test_flint_oxysculpt_gpu.mojo"
            "${ROOT}/tests/test_flint_taper_dsl.mojo"
            "${ROOT}/tests/test_flint_saturn_drafting.mojo"
            "${ROOT}/tests/test_flint_orbitscan_metrology.mojo"
            "${ROOT}/tests/test_flint_immersive_map.mojo"
            "${ROOT}/tests/test_flint_mojo_to_wgsl.mojo"
            "${ROOT}/tools/cad_v6_tool.mojo"
        )
        build_outs+=(
            "${ROOT}/build/flint-v6-predicates-topo-test"
            "${ROOT}/build/flint-v6-nurbs-ssi-test"
            "${ROOT}/build/flint-v6-fillet-shell-test"
            "${ROOT}/build/flint-v6-gcs-ap242-gpu-test"
            "${ROOT}/build/flint-v6-boolean-unified-test"
            "${ROOT}/build/flint-v6-feature-tree-test"
            "${ROOT}/build/flint-v6-hlr-shapefix-step-test"
            "${ROOT}/build/flint-v6-cli-mcp-test"
            "${ROOT}/build/flint-cadfit-gpu-test"
            "${ROOT}/build/flint-car-fillet-font-test"
            "${ROOT}/build/flint-car-1100-render-test"
            "${ROOT}/build/flint-sheet-metal-3mf-test"
            "${ROOT}/build/flint-joints-pdf-svg-test"
            "${ROOT}/build/flint-polybrush-gpu-test"
            "${ROOT}/build/flint-mesh2hair-gpu-test"
            "${ROOT}/build/flint-oxysculpt-gpu-test"
            "${ROOT}/build/flint-taper-dsl-test"
            "${ROOT}/build/flint-saturn-drafting-test"
            "${ROOT}/build/flint-orbitscan-metrology-test"
            "${ROOT}/build/flint-immersive-map-test"
            "${ROOT}/build/flint-mojo-to-wgsl-test"
            "${ROOT}/build/flint-cad-v6"
        )
        build_labels+=(
            "tests/test_flint_v6_predicates_topo.mojo -> build/flint-v6-predicates-topo-test"
            "tests/test_flint_v6_nurbs_ssi.mojo -> build/flint-v6-nurbs-ssi-test"
            "tests/test_flint_v6_fillet_shell.mojo -> build/flint-v6-fillet-shell-test"
            "tests/test_flint_v6_gcs_ap242_gpu.mojo -> build/flint-v6-gcs-ap242-gpu-test"
            "tests/test_flint_v6_boolean_unified.mojo -> build/flint-v6-boolean-unified-test"
            "tests/test_flint_v6_feature_tree.mojo -> build/flint-v6-feature-tree-test"
            "tests/test_flint_v6_hlr_shapefix_step.mojo -> build/flint-v6-hlr-shapefix-step-test"
            "tests/test_flint_v6_cli_mcp.mojo -> build/flint-v6-cli-mcp-test"
            "tests/test_flint_cadfit_gpu.mojo -> build/flint-cadfit-gpu-test"
            "tests/test_flint_car_fillet_font.mojo -> build/flint-car-fillet-font-test"
            "tests/test_flint_car_1100_render.mojo -> build/flint-car-1100-render-test"
            "tests/test_flint_sheet_metal_3mf.mojo -> build/flint-sheet-metal-3mf-test"
            "tests/test_flint_joints_pdf_svg.mojo -> build/flint-joints-pdf-svg-test"
            "tests/test_flint_polybrush_gpu.mojo -> build/flint-polybrush-gpu-test"
            "tests/test_flint_mesh2hair_gpu.mojo -> build/flint-mesh2hair-gpu-test"
            "tests/test_flint_oxysculpt_gpu.mojo -> build/flint-oxysculpt-gpu-test"
            "tests/test_flint_taper_dsl.mojo -> build/flint-taper-dsl-test"
            "tests/test_flint_saturn_drafting.mojo -> build/flint-saturn-drafting-test"
            "tests/test_flint_orbitscan_metrology.mojo -> build/flint-orbitscan-metrology-test"
            "tests/test_flint_immersive_map.mojo -> build/flint-immersive-map-test"
            "tests/test_flint_mojo_to_wgsl.mojo -> build/flint-mojo-to-wgsl-test"
            "tools/cad_v6_tool.mojo -> build/flint-cad-v6"
        )
    fi
    if [[ "$target" == "all" || "$target" == "test" || "$target" == "e2e" ]]; then
        build_srcs+=("${ROOT}/tests/test_e2e.mojo")
        build_outs+=("${ROOT}/build/flint-e2e")
        build_labels+=("tests/test_e2e.mojo -> build/flint-e2e")
    fi
    if [[ "$target" == "all" || "$target" == "test" || "$target" == "v5" ]]; then
        local v5_src
        for v5_src in "${ROOT}"/tests/test_flint_v5_*.mojo; do
            [[ -f "$v5_src" ]] || continue
            local v5_base
            v5_base="$(basename "$v5_src" .mojo)"
            build_srcs+=("$v5_src")
            build_outs+=("${ROOT}/build/v5/${v5_base}")
            build_labels+=("tests/${v5_base}.mojo -> build/v5/${v5_base}")
        done
    fi

    if [[ "$jobs" -le 1 || "${#build_srcs[@]}" -le 1 ]]; then
        local i
        for ((i = 0; i < ${#build_srcs[@]}; i++)); do
            echo "[Flint] Building ${build_labels[$i]} ..."
            compile_mojo "${build_srcs[$i]}" "${build_outs[$i]}"
        done
    else
        echo "[Flint] Building ${#build_srcs[@]} targets with ${jobs} parallel jobs..."
        local pids=()
        local i fail=0
        for ((i = 0; i < ${#build_srcs[@]}; i++)); do
            echo "[Flint] Building ${build_labels[$i]} ..."
            compile_mojo "${build_srcs[$i]}" "${build_outs[$i]}" &
            pids+=($!)
            if [[ "${#pids[@]}" -ge "$jobs" ]]; then
                wait "${pids[0]}" || fail=1
                pids=("${pids[@]:1}")
            fi
        done
        local p
        for p in "${pids[@]}"; do
            wait "$p" || fail=1
        done
        if [[ "$fail" -ne 0 ]]; then
            return 1
        fi
    fi
    echo "[Flint] Build complete."
}

cmd_run() {
    local run_opt="-O3"
    local run_args=()
    local passthrough=0
    while [[ $# -gt 0 ]]; do
        if [[ "$passthrough" -eq 1 ]]; then
            run_args+=("$1")
            shift
            continue
        fi
        case "$1" in
            --fast|-O1)
                run_opt="-O1"
                shift
                ;;
            --debug|-O0)
                run_opt="-O0"
                shift
                ;;
            --release|-O3)
                run_opt="-O3"
                shift
                ;;
            -h|--help)
                echo "Usage: flint run [--fast|-O1|--debug|-O0|--release|-O3] [-- <game args...>]"
                echo "  Builds and runs the Flint project defined by ./flint.toml."
                return 0
                ;;
            --)
                passthrough=1
                shift
                ;;
            *)
                passthrough=1
                run_args+=("$1")
                shift
                ;;
        esac
    done
    if [[ ! -f "${CALLER_PWD}/flint.toml" ]]; then
        echo "[Flint] ERROR: No flint.toml found in ${CALLER_PWD}. Run from a scaffolded Flint game directory or use 'play'/'world'/'studio'." >&2
        return 1
    fi
    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    local toml_file="${CALLER_PWD}/flint.toml"
    validate_project_flint_version "$toml_file" || return 1
    local proj_name proj_entry toml_werror toml_det_fp eff_werror eff_det_fp
    proj_name="$(read_flint_toml_value "$toml_file" "project" "name" || true)"
    proj_entry="$(read_flint_toml_value "$toml_file" "project" "entry" || true)"
    [[ -z "$proj_name" ]] && proj_name="$(basename "$CALLER_PWD")"
    [[ -z "$proj_entry" ]] && proj_entry="src/main.mojo"
    toml_werror="$(read_flint_toml_value "$toml_file" "engine" "werror" || echo "true")"
    toml_det_fp="$(read_flint_toml_value "$toml_file" "engine" "deterministic_fp" || echo "true")"
    eff_werror="${FLINT_WERROR:-1}"
    eff_det_fp="${FLINT_DETERMINISTIC_FP:-1}"
    [[ "$toml_werror" == "false" ]] && eff_werror="0"
    [[ "$toml_det_fp" == "false" ]] && eff_det_fp="0"
    local bin="${CALLER_PWD}/build/${proj_name}"
    echo "[Flint] Building ${proj_name} (${proj_entry}, ${run_opt}) -> ${bin} ..."
    FLINT_WERROR="$eff_werror" FLINT_DETERMINISTIC_FP="$eff_det_fp" \
        compile_mojo "${CALLER_PWD}/${proj_entry}" "$bin" "$run_opt" "${CALLER_PWD}/src"
    cd "$CALLER_PWD"
    exec "$bin" "${run_args[@]}"
}

cmd_pack() {
    cmd_build pack
    if [[ $# -eq 0 && -f "${CALLER_PWD}/flint.toml" ]]; then
        local pack_out
        pack_out="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" "assets" "pack_output" 1 || true)"
        [[ -z "$pack_out" ]] && pack_out="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" "project" "pak_path" 1 || true)"
        [[ -z "$pack_out" ]] && pack_out="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" "assets" "pak_path" 1 || true)"
        [[ -z "$pack_out" ]] && pack_out="build/assets.flpk"
        if [[ ! -d "${CALLER_PWD}/assets" ]]; then
            echo "[Flint Pack] ERROR: No assets/ directory found in ${CALLER_PWD}." >&2
            return 1
        fi
        local asset_files=()
        local f
        while IFS= read -r -d '' f; do
            asset_files+=("${f#${CALLER_PWD}/}")
        done < <(find "${CALLER_PWD}/assets" -type f -size +0c -print0 | sort -z)
        if [[ ${#asset_files[@]} -eq 0 ]]; then
            echo "[Flint Pack] ERROR: No non-empty asset files found under ${CALLER_PWD}/assets." >&2
            return 1
        fi
        (cd "$CALLER_PWD" && mkdir -p "$(dirname "$pack_out")" && "${ROOT}/build/flint-pack" "$pack_out" "${asset_files[@]}")
        return $?
    fi
    (cd "$CALLER_PWD" && "${ROOT}/build/flint-pack" "$@")
}

# Studio editor-model suites. They each import the whole Studio app, so they build at -O1
# (an -O3 build of each takes 4-8 min); `FLINT_STUDIO_TEST_OPT=-O3` restores full optimisation.
STUDIO_TEST_SUITES=(
    test_capture_quality
    test_creative_mesh_uv
    test_studio_phase0
    test_studio_viewport
    test_studio_identity
    test_studio_sessions
    test_studio_core_bugs
    test_studio_redesign_ui
    test_studio_agent_theatre
    test_studio_agent_hardening
    test_studio_review_fixes
    test_studio_scene_integrity
    test_studio_palette_ux
    test_studio_hierarchy_cache
    test_debug_line_handedness
    test_studio_art_mcp
)

# Core non-v5 standalone test suites wired directly into `cmd_build`/`cmd_test`/`tools/ci.sh`.
CORE_TEST_SUITES=(
    test_flint
    test_embedded_ide
    test_hygiene_and_cooker
    test_flint_v6_quick_wins
    test_flint_v6_build_dx_ci
    test_flint_v6_render_spine
    test_flint_v6_core_ecs_wasm
    test_flint_v6_wasm_jit
    test_wasm_jit_metering
    test_wasm_jit_rows
    test_arm64_sign
    test_jit_linux
    test_particle_prediction
    test_flint_v6_w2_platforms_webgpu
    test_flint_v6_w2_studio_ui_i18n
    test_flint_v6_w2_content_cad_ml
    test_flint_v6_w2_physics_rl_ai
    test_flint_v6_w2_character_anim
    test_flint_v6_w3_audio_voip_synth
    test_flint_v6_w3_worlds_3dtiles
    test_flint_v6_w3_netcode_crossplay
    test_flint_v6_w1_render_vfx
    test_flint_v6_w4_assets_proc_media
    test_flint_v6_w5_net_gameplay_ui
    test_flint_v6_v34_vertical_slice
    test_flint_v6_predicates_topo
    test_flint_v6_nurbs_ssi
    test_flint_v6_fillet_shell
    test_flint_v6_gcs_ap242_gpu
    test_flint_v6_boolean_unified
    test_flint_v6_feature_tree
    test_flint_v6_hlr_shapefix_step
    test_flint_v6_cli_mcp
    test_flint_cadfit_gpu
    test_flint_car_fillet_font
    test_flint_car_1100_render
    test_flint_sheet_metal_3mf
    test_flint_joints_pdf_svg
    test_flint_polybrush_gpu
    test_flint_mesh2hair_gpu
    test_flint_oxysculpt_gpu
    test_flint_taper_dsl
    test_flint_saturn_drafting
    test_flint_orbitscan_metrology
    test_flint_immersive_map
    test_flint_v24_scan_to_cad
    test_flint_v24_arch_studio
    test_flint_v24_char_studio
    test_flint_v24_anime_motion
    test_flint_mojo_to_wgsl
    test_flint_v11g_studio_hardening
    test_flint_v11g_media_and_ui
    test_e2e
    test_cycles
)

# Explicit allowlist of `tests/test_*.mojo` files that are imported & executed as sub-modules
# by a registered runner (never standalone orphans). Every entry must have a rationale.
TEST_RUNNER_ALLOWLIST=(
    "test_glb_rig_roundtrip"    # imported and executed by tests/test_flint.mojo
    "test_sketch_prop_physics"  # imported and executed by tests/test_flint.mojo
    "test_reference_fern"       # imported and executed by tests/test_flint_v5_assets_studio_mcp.mojo
    "test_kimodo"               # imported and executed by tests/test_flint_v5_ml_onnx.mojo
    "test_trellis2"             # imported and executed by tests/test_flint_v5_ml_onnx.mojo
    "test_hi3d"                 # imported and executed by tests/test_flint_v5_ml_onnx.mojo
)

verify_no_orphan_tests() {
    local f base registered orphans=()
    for f in "${ROOT}"/tests/test_*.mojo; do
        [[ -f "$f" ]] || continue
        base="$(basename "$f" .mojo)"
        [[ "$base" == test_flint_v5_* ]] && continue
        registered=0
        local item
        for item in "${CORE_TEST_SUITES[@]}" "${STUDIO_TEST_SUITES[@]}" "${TEST_RUNNER_ALLOWLIST[@]}"; do
            if [[ "$item" == "$base" ]]; then
                registered=1
                break
            fi
        done
        if [[ "$registered" -eq 0 ]]; then
            orphans+=("tests/${base}.mojo")
        fi
    done
    if [[ "${#orphans[@]}" -gt 0 ]]; then
        echo "[Flint] ERROR: Orphaned test suite(s) not registered in any runner or TEST_RUNNER_ALLOWLIST:" >&2
        local o
        for o in "${orphans[@]}"; do
            echo "  - ${o}" >&2
        done
        echo "[Flint] Register them in STUDIO_TEST_SUITES / CORE_TEST_SUITES (or name test_flint_v5_*.mojo), or add them with rationale to TEST_RUNNER_ALLOWLIST in tools/flint.sh." >&2
        return 1
    fi
    echo "[Flint] Anti-orphan test check passed (0 unregistered tests/test_*.mojo)."
    if [[ -f "${ROOT}/tools/flint_cli.py" ]] && command -v python3 >/dev/null 2>&1; then
        python3 "${ROOT}/tools/flint_cli.py" --check-orphans || return 1
    fi
    return 0
}

# Parallel Studio suite builds: FLINT_STUDIO_TEST_JOBS, else one job per ~8 GB of available
# memory (each compile of the whole editor peaks at a few GB), capped at 4.
studio_test_jobs() {
    if [[ -n "${FLINT_STUDIO_TEST_JOBS:-}" ]]; then
        echo "$FLINT_STUDIO_TEST_JOBS"
        return
    fi
    local avail_kb jobs
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    jobs=$(( ${avail_kb:-0} / (8 * 1024 * 1024) ))
    (( jobs > 4 )) && jobs=4
    (( jobs < 1 )) && jobs=1
    echo "$jobs"
}

build_studio_suites() {
    local opt="${FLINT_STUDIO_TEST_OPT:--O1}"
    local name jobs fail=0
    local pids=()
    jobs="$(studio_test_jobs)"
    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    mkdir -p "${ROOT}/build/studio-tests"
    for name in "${STUDIO_TEST_SUITES[@]}"; do
        [[ -f "${ROOT}/tests/${name}.mojo" ]] || continue
        echo "[Flint] Building tests/${name}.mojo -> build/studio-tests/${name} (${opt}) ..."
        if [[ "$jobs" -le 1 ]]; then
            compile_mojo "${ROOT}/tests/${name}.mojo" "${ROOT}/build/studio-tests/${name}" "$opt"
            continue
        fi
        compile_mojo "${ROOT}/tests/${name}.mojo" "${ROOT}/build/studio-tests/${name}" "$opt" &
        pids+=($!)
        if [[ "${#pids[@]}" -ge "$jobs" ]]; then
            wait "${pids[0]}" || fail=1
            pids=("${pids[@]:1}")
        fi
    done
    local p
    for p in "${pids[@]}"; do
        wait "$p" || fail=1
    done
    return "$fail"
}

run_studio_suite_bin() {
    local bin="$1" state_dir rc=0
    echo "[Flint] Running ${bin#${ROOT}/}..."
    # Each suite gets an empty XDG state dir: Studio saves its dock layout on shutdown, and a
    # layout left behind by one suite (or by the user's own Studio) changes panel sizes in the next.
    # The suites' async gameplay builds need a real compiler (a missing one must not pass as a
    # "failed build"), so hand them the resolved toolchain.
    resolve_mojo
    state_dir="$(mktemp -d "${TMPDIR:-/tmp}/flint-studio-test-state.XXXXXX")"
    local mojo_dir
    mojo_dir="$(dirname -- "$MOJO_BIN")"
    XDG_STATE_HOME="$state_dir" FLINT_MOJO_BIN="${FLINT_MOJO_BIN:-$MOJO_BIN}" \
        MOJO_PREFIX="${MOJO_PREFIX:-$(dirname -- "$mojo_dir")}" PATH="${mojo_dir}:${PATH}" "$bin" || rc=$?
    rm -rf "$state_dir"
    return "$rc"
}

run_studio_suites() {
    local name
    for name in "${STUDIO_TEST_SUITES[@]}"; do
        [[ -x "${ROOT}/build/studio-tests/${name}" ]] || continue
        run_studio_suite_bin "${ROOT}/build/studio-tests/${name}"
    done
}

# One Studio suite at the gate's -O3, so optimiser-only miscompiles in the Studio app surface
# (every other Studio suite builds at -O1 to keep the gate's compile time down).
STUDIO_O3_SUITE="${FLINT_STUDIO_O3_SUITE:-test_studio_core_bugs}"

build_and_run_studio_o3_suite() {
    mkdir -p "${ROOT}/build/studio-tests-o3"
    echo "[Flint] Building tests/${STUDIO_O3_SUITE}.mojo -> build/studio-tests-o3/${STUDIO_O3_SUITE} (-O3) ..."
    compile_mojo "${ROOT}/tests/${STUDIO_O3_SUITE}.mojo" "${ROOT}/build/studio-tests-o3/${STUDIO_O3_SUITE}" "-O3"
    run_studio_suite_bin "${ROOT}/build/studio-tests-o3/${STUDIO_O3_SUITE}"
}

# Standalone motion-editor (`examples/motion`) is retired (#107); motion/timeline editing
# is integrated directly into Flint Studio's Timeline panel (`flint.sh studio --panel timeline`).
build_and_check_motion_editor() {
    echo "[Flint] Standalone motion-editor retired (#107); timeline tests run in Studio's integrated timeline suite."
    return 0
}

# Studio E2E suite (tests/e2e_studio). The gate runs tier 1 with its .mojo tests compiled in
# parallel at -O1; `FLINT_GATE_E2E_TIERS="1 2"` (or "all") widens it. Tiers 2-4 take far longer
# (tier 2 alone ~11 min), so they run in CI's e2e-studio job / `flint.sh test e2e-studio --extended`.
run_studio_e2e() {
    resolve_mojo
    local tier
    for tier in ${FLINT_GATE_E2E_TIERS:-1}; do
        MOJO="$MOJO_BIN" bash "${ROOT}/tests/e2e_studio/run_studio_e2e.sh" --tier "$tier" \
            --opt "${FLINT_STUDIO_E2E_OPT:--O1}" --jobs "${FLINT_STUDIO_E2E_JOBS:-6}"
    done
}

# True when a Vulkan loader, an ICD manifest and a GPU device node are all present: the same
# signals `flint.sh doctor` reports. The gate then requires GPU-only test blocks to really run.
gpu_present() {
    local have_loader=0 icd=0 dev=0 f
    for f in /usr/lib/x86_64-linux-gnu/libvulkan.so.1 /usr/lib/aarch64-linux-gnu/libvulkan.so.1 \
             /usr/lib64/libvulkan.so.1 /usr/lib/libvulkan.so.1; do
        [[ -e "$f" ]] && { have_loader=1; break; }
    done
    if [[ "$have_loader" != 1 ]]; then
        local ld_cache
        ld_cache="$(ldconfig -p 2>/dev/null || true)"
        if grep -Fq 'libvulkan.so.1' <<<"$ld_cache"; then
            have_loader=1
        fi
    fi
    for f in /usr/share/vulkan/icd.d/*.json /etc/vulkan/icd.d/*.json; do
        [[ -e "$f" && "$(basename "$f")" != lvp_icd* ]] && { icd=1; break; }
    done
    for f in /dev/dri/renderD* /dev/nvidia0; do
        [[ -e "$f" ]] && { dev=1; break; }
    done
    [[ "$have_loader" == 1 && "$icd" == 1 && "$dev" == 1 ]]
}

run_v5_suites() {
    local req_suite
    for req_suite in \
        test_flint_v5_formframe_pipeline \
        test_flint_v5_direct3d_v3; do
        if [[ ! -x "${ROOT}/build/v5/${req_suite}" ]]; then
            echo "[Flint] ERROR: required v5 cutover suite build/v5/${req_suite} missing" >&2
            return 1
        fi
    done
    local v5_bin
    for v5_bin in "${ROOT}"/build/v5/test_flint_v5_*; do
        [[ -x "$v5_bin" ]] || continue
        echo "[Flint] Running $(basename "$v5_bin")..."
        "$v5_bin"
    done
}

run_cad_v6_suites() {
    echo "[Flint] Running Flint v6 CAD Predicates & Topology test suite..."
    "${ROOT}/build/flint-v6-predicates-topo-test"
    echo "[Flint] Running Flint v6 CAD NURBS & SSI test suite..."
    "${ROOT}/build/flint-v6-nurbs-ssi-test"
    echo "[Flint] Running Flint v6 CAD Fillet & Shell test suite..."
    "${ROOT}/build/flint-v6-fillet-shell-test"
    echo "[Flint] Running Flint v6 CAD GCS/AP242/GPU test suite..."
    "${ROOT}/build/flint-v6-gcs-ap242-gpu-test"
    echo "[Flint] Running Flint v6 CAD Unified Boolean test suite..."
    "${ROOT}/build/flint-v6-boolean-unified-test"
    echo "[Flint] Running Flint v6 CAD Feature Tree test suite..."
    "${ROOT}/build/flint-v6-feature-tree-test"
    echo "[Flint] Running Flint v6 CAD HLR/ShapeFix/STEP test suite..."
    "${ROOT}/build/flint-v6-hlr-shapefix-step-test"
    echo "[Flint] Running Flint v6 CAD CLI & MCP test suite..."
    "${ROOT}/build/flint-v6-cli-mcp-test"
    echo "[Flint] Running Flint MIT CADFit GPU Hybrid Optimizer test suite..."
    "${ROOT}/build/flint-cadfit-gpu-test"
    echo "[Flint] Running Flint Car-Scale Multi-Station Fillet & TTF Curved B-Rep Text test suite..."
    "${ROOT}/build/flint-car-fillet-font-test"
    echo "[Flint] Running Flint 1,100-Part Car Assembly & Zero-Blender Studio Render test suite..."
    "${ROOT}/build/flint-car-1100-render-test"
    echo "[Flint] Running Flint Sheet Metal K-Factor & .3mf Slicer test suite..."
    "${ROOT}/build/flint-sheet-metal-3mf-test"
    echo "[Flint] Running Flint Kinematic Joints, .svg Sketch & Vector .pdf Drawing test suite..."
    "${ROOT}/build/flint-joints-pdf-svg-test"
    echo "[Flint] Running Flint Polybrush GPU Mesh Sculpting, Painting & Scattering test suite..."
    "${ROOT}/build/flint-polybrush-gpu-test"
    echo "[Flint] Running Flint Mesh2Hair GPU Grooming, FTL-XPBD Physics & Ogawa Alembic test suite..."
    "${ROOT}/build/flint-mesh2hair-gpu-test"
    echo "[Flint] Running Flint OxySculpt GPU Digital Clay, VDB Remesh & 3D-Print Prep test suite..."
    "${ROOT}/build/flint-oxysculpt-gpu-test"
    echo "[Flint] Running Flint Taper Parametric Solid DSL & Atomic Deliver test suite..."
    "${ROOT}/build/flint-taper-dsl-test"
    echo "[Flint] Running Flint SaturnCAD Evidence-Driven 2D Drafting & Independent OQA test suite..."
    "${ROOT}/build/flint-saturn-drafting-test"
    echo "[Flint] Running Flint OrbitScan Metrology, 4-LED Photometric Stereo & 14-Printer Pack test suite..."
    "${ROOT}/build/flint-orbitscan-metrology-test"
    echo "[Flint] Running Flint ImmersiveMap Core (PMTiles v3, MVT, Relief & Planner) test suite..."
    "${ROOT}/build/flint-immersive-map-test"
    echo "[Flint] Running Flint Pure-Mojo -> WGSL Shader Compiler test suite..."
    "${ROOT}/build/flint-mojo-to-wgsl-test"
    echo "[Flint] Building & smoke-checking Flint v6 Native CAD CLI (tools/cad_v6_tool.mojo -> build/flint-cad-v6 info)..."
    resolve_mojo
    compile_mojo "${ROOT}/tools/cad_v6_tool.mojo" "${ROOT}/build/flint-cad-v6"
    local v6_info_out
    v6_info_out="$("${ROOT}/build/flint-cad-v6" info)"
    echo "$v6_info_out"
    if [[ "$v6_info_out" != *'"ok": true'* || "$v6_info_out" != *'"module_count": 14'* ]]; then
        echo "[Flint] ERROR: build/flint-cad-v6 info smoke check failed" >&2
        return 1
    fi
    local v6_extra_cmd v6_extra_out
    for v6_extra_cmd in "threert-hybrid" "cad-agent" "neko-anim" "uspace-stream"; do
        v6_extra_out="$("${ROOT}/build/flint-cad-v6" "$v6_extra_cmd")"
        if [[ "$v6_extra_out" != *'"ok": true'* ]]; then
            echo "[Flint] ERROR: build/flint-cad-v6 ${v6_extra_cmd} smoke check failed" >&2
            return 1
        fi
    done
    if [[ -f "${ROOT}/tools/flint_cad_mcp.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint] Running Flint v6 CAD MCP Server self-test (tools/flint_cad_mcp.py --self-test)..."
        python3 "${ROOT}/tools/flint_cad_mcp.py" --self-test
    fi
}

cmd_test() {
    local sub="${1:-}"
    if [[ "$CALLER_PWD" != "$ROOT" && -f "${CALLER_PWD}/flint.toml" ]]; then
        case "$sub" in
            ""|--fast|-O1|--debug|-O0|--release|-O3|--filter|-h|--help)
                python3 "${ROOT}/tools/flint_cli.py" test --project "$CALLER_PWD" "$@"
                return $?
                ;;
        esac
    fi
    if [[ ("$sub" == "--list-studio-suites" || "$sub" == "studio") && ( -n "${FLINT_STUDIO_SHARDS:-}" || -n "${FLINT_STUDIO_SHARD:-}" ) ]]; then
        local shard="${FLINT_STUDIO_SHARD:-}" count="${FLINT_STUDIO_SHARDS:-}"
        if [[ ! "$shard" =~ ^(0|[1-9][0-9]*)$ || ! "$count" =~ ^[1-9][0-9]*$ ]] ||
           (( shard >= count || count > ${#STUDIO_TEST_SUITES[@]} )); then
            echo "[Flint] Invalid Studio shard $shard of $count" >&2
            return 2
        fi
        local -a subset=()
        local index
        for ((index=shard; index<${#STUDIO_TEST_SUITES[@]}; index+=count)); do
            subset+=("${STUDIO_TEST_SUITES[index]}")
        done
        STUDIO_TEST_SUITES=("${subset[@]}")
    fi
    if [[ "$sub" == "--list-studio-suites" ]]; then
        printf '%s\n' "${STUDIO_TEST_SUITES[@]}"
        return 0
    elif [[ "$sub" == "--check-orphans" ]]; then
        verify_no_orphan_tests
        return $?
    elif [[ "$sub" == "e2e" ]]; then
        cmd_build e2e
        echo "[Flint] Running Flint Engine E2E test suite..."
        "${ROOT}/build/flint-e2e"
    elif [[ "$sub" == "unit" ]]; then
        cmd_build unit
        echo "[Flint] Running Flint Engine unit test suite..."
        "${ROOT}/build/flint-test"
        echo "[Flint] Running Flint Embedded IDE test suite..."
        "${ROOT}/build/flint-embedded-ide-test"
        echo "[Flint] Running Flint Hygiene & Cooker test suite..."
        "${ROOT}/build/flint-hygiene-cooker-test"
        echo "[Flint] Running Flint v6 Quick Wins test suite..."
        "${ROOT}/build/flint-v6-quick-wins-test"
        echo "[Flint] Running Flint v6 Build/DX/CI test suite..."
        "${ROOT}/build/flint-v6-build-dx-ci-test"
        echo "[Flint] Running Flint v6 Render Spine test suite..."
        "${ROOT}/build/flint-v6-render-spine-test"
        echo "[Flint] Running Flint v6 Core/ECS/Wasm test suite..."
        "${ROOT}/build/flint-v6-core-ecs-wasm-test"
        echo "[Flint] Running Flint v6 Wasm W^X JIT test suite..."
        "${ROOT}/build/flint-v6-wasm-jit-test"
        "${ROOT}/build/flint-wasm-jit-metering-test"
        "${ROOT}/build/flint-wasm-jit-rows-test"
        "${ROOT}/build/flint-arm64-sign-test"
        "${ROOT}/build/flint-jit-linux-test"
        "${ROOT}/build/flint-particle-prediction-test"
        "${ROOT}/build/flint-v6-v34-vertical-slice-test"
        echo "[Flint] Running Flint v6 W1 Render/VFX test suite..."
        "${ROOT}/build/flint-v6-w1-render-vfx-test"
        echo "[Flint] Running Flint v6 W2 Platforms/WebGPU test suite..."
        "${ROOT}/build/flint-v6-w2-platforms-webgpu-test"
        echo "[Flint] Running Flint v6 W2 Studio/UI/i18n test suite..."
        "${ROOT}/build/flint-v6-w2-studio-ui-i18n-test"
        echo "[Flint] Running Flint v6 W2 Content/CAD/ML test suite..."
        "${ROOT}/build/flint-v6-w2-content-cad-ml-test"
        echo "[Flint] Running Flint v6 W2 Physics/RL/AI test suite..."
        "${ROOT}/build/flint-v6-w2-physics-rl-ai-test"
        echo "[Flint] Running Flint v6 W2 Character/Anim test suite..."
        "${ROOT}/build/flint-v6-w2-character-anim-test"
        echo "[Flint] Running Flint v6 W3 Audio/VOIP/Synth test suite..."
        "${ROOT}/build/flint-v6-w3-audio-voip-synth-test"
        echo "[Flint] Running Flint v6 W3 Worlds/Terrain/3DTiles test suite..."
        "${ROOT}/build/flint-v6-w3-worlds-3dtiles-test"
        echo "[Flint] Running Flint v6 W3 Netcode/Crossplay/Gameplay test suite..."
        "${ROOT}/build/flint-v6-w3-netcode-crossplay-test"
        echo "[Flint] Running Flint v6 W4 Assets/Procedural/Media test suite..."
        "${ROOT}/build/flint-v6-w4-assets-proc-media-test"
        echo "[Flint] Running Flint v6 W5 Net/Gameplay/UI test suite..."
        "${ROOT}/build/flint-v6-w5-net-gameplay-ui-test"
        run_cad_v6_suites
        echo "[Flint] Running Flint v11g Studio Hardening test suite..."
        "${ROOT}/build/flint-v11g-studio-hardening-test"
        echo "[Flint] Running Flint v11g Media & UI test suite..."
        "${ROOT}/build/flint-v11g-media-and-ui-test"
    elif [[ "$sub" == "cad-v6" ]]; then
        shift
        cmd_build cad-v6 "$@"
        run_cad_v6_suites
    elif [[ "$sub" == "v5" ]]; then
        cmd_build v5
        run_v5_suites
    elif [[ "$sub" == "studio" ]]; then
        resolve_mojo  # the other branches get it via cmd_build
        build_studio_suites
        if [[ "${2:-}" == "--build-only" ]]; then
            return 0
        fi
        run_studio_suites
        bash "${ROOT}/tests/test_studio_ide.sh"
        bash "${ROOT}/tests/test_studio_profile_compare.sh"
    elif [[ "$sub" == "e2e-studio" ]]; then
        shift
        resolve_mojo
        if [[ "${1:-}" == "--all" || "${1:-}" == "--extended" ]]; then
            # --all: tiers 1-4; --extended: the tiers the gate skips (2-4). Same -O1 / parallel
            # compile settings as the gate's tier 1 (CI's e2e-studio job runs --extended).
            local e2e_tiers="1 2 3 4"
            [[ "$1" == "--extended" ]] && e2e_tiers="2 3 4"
            shift
            FLINT_GATE_E2E_TIERS="$e2e_tiers" run_studio_e2e
        else
            MOJO="$MOJO_BIN" bash "${ROOT}/tests/e2e_studio/run_studio_e2e.sh" "$@"
        fi
    elif [[ "$sub" == "e2e-creative-3d" ]]; then
        shift
        resolve_mojo
        MOJO="$MOJO_BIN" bash "${ROOT}/tests/e2e_creative_3d/run_all.sh" "$@"
    elif [[ "$sub" == "e2e-all" ]]; then
        shift
        resolve_mojo
        MOJO="$MOJO_BIN" python3 "${ROOT}/tools/flint_cli.py" --suite all "$@"
    elif [[ "$sub" == "e2e-opaque" ]]; then
        shift
        resolve_mojo
        MOJO="$MOJO_BIN" python3 "${ROOT}/tools/flint_cli.py" --suite e2e_opaque "$@"
    elif [[ "$sub" == "e2e-list" ]]; then
        shift
        python3 "${ROOT}/tools/flint_cli.py" --list "$@"
    else
        cmd_build test
        echo "[Flint] Running Flint Engine test suite..."
        "${ROOT}/build/flint-test"
        echo "[Flint] Running Flint Embedded IDE test suite..."
        "${ROOT}/build/flint-embedded-ide-test"
        echo "[Flint] Running Flint Hygiene & Cooker test suite..."
        "${ROOT}/build/flint-hygiene-cooker-test"
        echo "[Flint] Running Flint v6 Quick Wins test suite..."
        "${ROOT}/build/flint-v6-quick-wins-test"
        echo "[Flint] Running Flint v6 Build/DX/CI test suite..."
        "${ROOT}/build/flint-v6-build-dx-ci-test"
        echo "[Flint] Running Flint v6 Render Spine test suite..."
        "${ROOT}/build/flint-v6-render-spine-test"
        echo "[Flint] Running Flint v6 Core/ECS/Wasm test suite..."
        "${ROOT}/build/flint-v6-core-ecs-wasm-test"
        echo "[Flint] Running Flint v6 Wasm W^X JIT test suite..."
        "${ROOT}/build/flint-v6-wasm-jit-test"
        "${ROOT}/build/flint-wasm-jit-metering-test"
        "${ROOT}/build/flint-wasm-jit-rows-test"
        "${ROOT}/build/flint-arm64-sign-test"
        "${ROOT}/build/flint-jit-linux-test"
        "${ROOT}/build/flint-particle-prediction-test"
        "${ROOT}/build/flint-v6-v34-vertical-slice-test"
        echo "[Flint] Running Flint v6 W1 Render/VFX test suite..."
        "${ROOT}/build/flint-v6-w1-render-vfx-test"
        echo "[Flint] Running Flint v6 W2 Platforms/WebGPU test suite..."
        "${ROOT}/build/flint-v6-w2-platforms-webgpu-test"
        echo "[Flint] Running Flint v6 W2 Studio/UI/i18n test suite..."
        "${ROOT}/build/flint-v6-w2-studio-ui-i18n-test"
        echo "[Flint] Running Flint v6 W2 Content/CAD/ML test suite..."
        "${ROOT}/build/flint-v6-w2-content-cad-ml-test"
        echo "[Flint] Running Flint v6 W2 Physics/RL/AI test suite..."
        "${ROOT}/build/flint-v6-w2-physics-rl-ai-test"
        echo "[Flint] Running Flint v6 W2 Character/Anim test suite..."
        "${ROOT}/build/flint-v6-w2-character-anim-test"
        echo "[Flint] Running Flint v6 W3 Audio/VOIP/Synth test suite..."
        "${ROOT}/build/flint-v6-w3-audio-voip-synth-test"
        echo "[Flint] Running Flint v6 W3 Worlds/Terrain/3DTiles test suite..."
        "${ROOT}/build/flint-v6-w3-worlds-3dtiles-test"
        echo "[Flint] Running Flint v6 W3 Netcode/Crossplay/Gameplay test suite..."
        "${ROOT}/build/flint-v6-w3-netcode-crossplay-test"
        echo "[Flint] Running Flint v6 W4 Assets/Procedural/Media test suite..."
        "${ROOT}/build/flint-v6-w4-assets-proc-media-test"
        echo "[Flint] Running Flint v6 W5 Net/Gameplay/UI test suite..."
        "${ROOT}/build/flint-v6-w5-net-gameplay-ui-test"
        run_cad_v6_suites
        echo "[Flint] Running Flint v11g Studio Hardening test suite..."
        "${ROOT}/build/flint-v11g-studio-hardening-test"
        echo "[Flint] Running Flint v11g Media & UI test suite..."
        "${ROOT}/build/flint-v11g-media-and-ui-test"
        echo "[Flint] Running Flint Engine E2E test suite..."
        "${ROOT}/build/flint-e2e"
        run_v5_suites
        echo "[Flint] Running Studio editor-model suites (-O1)..."
        build_studio_suites
        run_studio_suites
        echo "[Flint] Running Studio IDE & Profile Compare headless suites..."
        bash "${ROOT}/tests/test_studio_ide.sh"
        bash "${ROOT}/tests/test_studio_profile_compare.sh"
    fi
}

cmd_lab() {
    local target=""
    local opt="-O3"
    local run_args=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --fast) opt="-O1"; shift ;;
            -h|--help)
                echo "Usage: bash tools/flint.sh lab <physics|anim|render|audio_ui|net|world_stream|all> [--fast] [-- args...]"
                echo "  Compiles labs/lab_<name>.mojo (-O3 default, -O1 with --fast) and runs subsystem benchmarks."
                return 0
                ;;
            --) shift; run_args=("$@"); break ;;
            *)
                if [[ -z "$target" ]]; then
                    target="$1"
                else
                    run_args+=("$1")
                fi
                shift
                ;;
        esac
    done

    if [[ -z "$target" ]]; then
        echo "Usage: bash tools/flint.sh lab <physics|anim|render|audio_ui|net|world_stream|all> [--fast]" >&2
        return 1
    fi

    local labs=()
    case "$target" in
        physics|anim|render|audio_ui|net|world_stream)
            labs=("$target")
            ;;
        all)
            labs=("physics" "anim" "render" "audio_ui" "net" "world_stream")
            ;;
        *)
            echo "[Flint Lab] ERROR: Unknown lab '$target'. Expected one of: physics, anim, render, audio_ui, net, world_stream, all." >&2
            return 1
            ;;
    esac

    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    mkdir -p "${ROOT}/build/labs"

    local lab_name
    for lab_name in "${labs[@]}"; do
        local src="${ROOT}/labs/lab_${lab_name}.mojo"
        if [[ ! -f "$src" ]]; then
            echo "[Flint Lab] ERROR: Missing lab source at ${src}" >&2
            return 1
        fi
        local out="${ROOT}/build/labs/flint-lab-${lab_name}"
        echo "[Flint Lab] Compiling labs/lab_${lab_name}.mojo (${opt}) ..."
        compile_mojo "$src" "$out" "$opt"
        # Freshly linked binaries are in the page cache, but a reused binary
        # may fault in whole code paths during a short timed case. Read just
        # the executable before launch so both builds have the same I/O setup.
        echo "[Flint Lab] Reading lab_${lab_name} executable into the page cache ..."
        cat "$out" > /dev/null
        echo "[Flint Lab] Executing lab_${lab_name} ..."
        "$out" "${run_args[@]+"${run_args[@]}"}"
    done
}

# Run the installed terminal IDE with this project's compiler, sources and session.
cmd_studio_ide() {
    local mode="$1"
    shift
    (( $# <= 1 )) || { echo "studio --ide [FILE[:LINE[:COLUMN]]]" >&2; return 2; }
    cd "$CALLER_PWD"
    local ide="${FLINT_TURBOMOJO:-}" location="${1:-}" suffix="" project="$PWD"
    local gui_args=()
    if [[ "$mode" == --moves ]]; then
        mode=--ide-gui
        gui_args=(--moves)
    fi
    local program=tmide override=FLINT_TURBOMOJO
    if [[ "$mode" == --ide-gui ]]; then
        program=tmide-gui
        override=FLINT_TURBOMOJO_GUI
        ide="${FLINT_TURBOMOJO_GUI:-}"
    fi
    if [[ -z "$ide" ]]; then
        ide="$(command -v "$program" || true)"
        [[ -n "$ide" ]] || ide="$HOME/IDE/build/$program"
    fi
    [[ -f "$ide" && -x "$ide" ]] || { echo "Install $program or set $override to its executable." >&2; return 1; }
    ide="$(realpath -- "$ide")"
    local parent="$project"
    while [[ ! -f "$parent/flint.toml" && "$parent" != / ]]; do
        parent="$(dirname -- "$parent")"
    done
    if [[ -f "$parent/flint.toml" ]]; then project="$parent"; fi
    if [[ -z "$location" ]]; then
        if [[ -f "$project/flint.toml" ]]; then
            location="$(read_flint_toml_value "$project/flint.toml" project entry || true)"
            location="${location:-src/main.mojo}"
            [[ "$location" == /* ]] || location="$project/$location"
        else
            project="$ROOT"
            location="$ROOT/examples/studio/main.mojo"
        fi
    fi
    # Match TurboMojo's FILE:LINE:COL grammar. A literal filename takes priority.
    if [[ ! -f "$location" && "$location" =~ ^(.+):([0-9]+)$ ]]; then
        location="${BASH_REMATCH[1]}"
        suffix=":${BASH_REMATCH[2]}"
        if [[ ! -f "$location" && "$location" =~ ^(.+):([0-9]+)$ ]]; then
            location="${BASH_REMATCH[1]}"
            suffix=":${BASH_REMATCH[2]}$suffix"
        fi
        if [[ "$suffix" =~ :0+(:|$) ]]; then
            echo "Source line and column numbers start at 1." >&2
            return 2
        fi
    fi
    [[ -f "$location" ]] || { echo "Source file does not exist: $location" >&2; return 1; }
    location="$(realpath -- "$location")$suffix"
    cd "$project"
    resolve_mojo
    export PATH="$(dirname "$MOJO_BIN"):$PATH"
    if [[ -f flint.toml ]]; then
        mkdir -p build/flint-ide
        local imports="build/flint-ide/engine-src"
        if [[ ! -e "$imports" || -L "$imports" ]]; then
            ln -sfnT -- "$ROOT/src" "$imports"
        else
            echo "Expected an engine source link at $project/$imports" >&2
            return 1
        fi
    fi
    local base="${FLINT_IDE_STATE_BASE:-${XDG_STATE_HOME:-$HOME/.local/state}}" key
    key="$(printf '%s' "$PWD" | sha256sum)"
    local state="$base/flint/ide/${key%% *}"
    mkdir -p -- "$state"
    if [[ "$mode" == --ide-embedded || "$mode" == --ide-gui ]]; then
        # Each live pane owns its buffers and IPC files. Reuse its history on subsequent launches.
        local slot=1 pane
        while :; do
            pane="$state/${mode#--ide-}-$slot"
            mkdir -p -- "$pane"
            exec 9>"$pane/session.lock"
            flock -n 9 && break
            slot=$((slot + 1))
        done
        exec env "TERM=xterm-256color" "COLORTERM=truecolor" "FLINT_IDE_STATE_BASE=$base" \
            "XDG_STATE_HOME=$pane" "TURBOMOJO_COMPILER=${TURBOMOJO_COMPILER:-$MOJO_BIN}" "$ide" "${gui_args[@]}" "$location"
    fi
    local cmd=(env "FLINT_IDE_STATE_BASE=$base" "XDG_STATE_HOME=$state" "PATH=$PATH"
        "TURBOMOJO_COMPILER=${TURBOMOJO_COMPILER:-$MOJO_BIN}"
        "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" "MODULAR_HOME=${MODULAR_HOME:-}" "$ide" --reuse "$location")
    if [[ "$mode" == --ide && -t 0 && -t 1 ]]; then
        exec "${cmd[@]}"
    fi
    if [[ -s "$state/turbomojo/ide-state.json" ]] &&
        TERM=xterm-256color "${cmd[@]}" </dev/null >/dev/null 2>&1; then
        return 0
    fi
    # A terminal-launched --reuse falls back to a full interactive session on first use.
    if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
        echo "Open Studio --ide in an interactive terminal or launch it on a desktop." >&2
        return 1
    elif command -v gnome-terminal >/dev/null; then
        gnome-terminal --working-directory="$project" -- "${cmd[@]}"
    elif command -v x-terminal-emulator >/dev/null; then
        x-terminal-emulator -e "${cmd[@]}" </dev/null &
    else
        echo "No desktop terminal found. Run studio --ide in your terminal." >&2
        return 1
    fi
}

cmd_studio() {
    export FLINT_STUDIO_IDE_LAUNCHER="$ROOT/tools/flint.sh"
    export FLINT_STUDIO_PROJECT="$CALLER_PWD"
    export FLINT_STUDIO_IDE_FILE=""
    case "${1:-}" in
        --ide|--ide-window|--ide-embedded|--ide-gui|--moves) cmd_studio_ide "$@"; return ;;
        --material-export)
            shift
            resolve_mojo
            compile_mojo "$ROOT/tools/creative_export.mojo" "$ROOT/build/flint-creative-export" "-O3" ""
            (cd "$CALLER_PWD" && "$ROOT/build/flint-creative-export" "$@")
            return
            ;;
        --build-video-worker)
            resolve_mojo
            compile_mojo "$ROOT/tools/creative_video.mojo" "$ROOT/build/flint-creative-video" "-O3" "$ROOT/tools"
            return
            ;;
        --build-image-worker)
            resolve_mojo
            compile_mojo "$ROOT/tools/creative_image.mojo" "$ROOT/build/flint-creative-image" "-O3" "$ROOT/tools"
            return
            ;;
        --takes)
            shift
            resolve_mojo
            write_build_stamp "$MOJO_BIN"
            compile_mojo "$ROOT/examples/kimodo/takes.mojo" "$ROOT/build/flint-takes" "-O3" "$ROOT/examples/kimodo"
            cd "$CALLER_PWD"
            exec "$ROOT/build/flint-takes" "$@"
            ;;
        --kimodo)
            shift
            resolve_mojo
            write_build_stamp "$MOJO_BIN"
            compile_mojo "$ROOT/examples/kimodo/main.mojo" "$ROOT/build/flint-kimodo" "-O3" "$ROOT/examples/kimodo"
            cd "$CALLER_PWD"
            exec "$ROOT/build/flint-kimodo" "$@"
            ;;
        --compare|--build-profiles)
            local action="$1" viewer="${ROOT}/build/flint-profile-studio"
            shift
            resolve_mojo
            write_build_stamp "$MOJO_BIN"
            compile_mojo "${ROOT}/examples/profile/main.mojo" "$viewer" "-O3" ""
            if [[ "$action" == "--compare" ]]; then
                (cd "$CALLER_PWD" && "$viewer" "$@")
                return
            fi
            local profiles=() selection selected
            mapfile -t profiles < <(profile_names)
            (( ${#profiles[@]} )) || { echo "No build profiles in $CALLER_PWD/flint.toml" >&2; return 1; }
            selection="$(mktemp)"
            "$viewer" --pick "$selection" "${profiles[@]}" || { rm -f "$selection"; return 1; }
            selected="$(cat "$selection")"
            rm -f "$selection"
            [[ -n "$selected" ]] || return 0
            cmd_package --profile "$selected"
            return ;;
        --capture)
            shift
            if [[ "${1:-}" == "--ssh" ]]; then
                [[ $# == 4 && -n "$2" && "$2" != -* ]] || { echo "studio --capture --ssh HOST REMOTE_TRACE LOCAL_TRACE" >&2; return 1; }
                (cd "$CALLER_PWD" && remote_capture "$2" "$3" "$4")
                return
            fi
            [[ $# == 1 ]] || { echo "studio --capture TRACE_PATH" >&2; return 1; }
            (cd "$CALLER_PWD" && request_capture "$1")
            return ;;
    esac
    if [[ "${1:-}" == "--motion" || "${1:-}" == "motion-editor" ]]; then
        shift
        echo "[Flint Studio] Note: standalone motion-editor is retired (#107); routing to Studio's integrated Timeline panel (--panel timeline)." >&2
        set -- --panel timeline "$@"
    elif [[ "${1:-}" == "--combat" || "${1:-}" == "--room" ]]; then
        local tool="${1#--}"
        shift
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        local source="" binary="" include=""
        if [[ -f "${CALLER_PWD}/flint.toml" ]]; then
            local entry
            entry="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" studio "${tool}_entry" || true)"
            if [[ -n "$entry" ]]; then
                source="${CALLER_PWD}/$entry"
                binary="${CALLER_PWD}/build/flint-${tool}"
                include="${CALLER_PWD}/src"
            fi
        fi
        if [[ -z "$include" ]]; then
            echo "studio --$tool needs a project with [studio] ${tool}_entry in flint.toml" >&2
            return 1
        fi
        export FLINT_STUDIO_IDE_FILE="$source"
        compile_mojo "$source" "$binary" "-O3" "$include"
        cd "$CALLER_PWD"
        exec "$binary" "$@"
    fi
    if [[ ! -f "${ROOT}/examples/studio/main.mojo" ]]; then
        echo "[Flint Studio] ERROR: examples/studio/main.mojo not found." >&2
        exit 1
    fi
    local is_mcp=0
    local proj_raw=""
    local has_proj_flag=0
    local argv_arr=("$@")
    local idx=0
    while [[ "$idx" -lt ${#argv_arr[@]} ]]; do
        local cur="${argv_arr[$idx]}"
        if [[ "$cur" == "--mcp-stdio" ]]; then
            is_mcp=1
        elif [[ "$cur" == "--project" ]]; then
            if [[ $((idx + 1)) -ge ${#argv_arr[@]} ]]; then
                echo "[Flint Studio] ERROR: --project requires a directory argument." >&2
                return 1
            fi
            idx=$((idx + 1))
            proj_raw="${argv_arr[$idx]}"
            has_proj_flag=1
        elif [[ "$cur" == --project=* ]]; then
            proj_raw="${cur#--project=}"
            has_proj_flag=1
        fi
        idx=$((idx + 1))
    done
    if [[ "$has_proj_flag" -eq 1 ]]; then
        if [[ -z "$proj_raw" ]]; then
            echo "[Flint Studio] ERROR: --project requires a non-empty directory." >&2
            return 1
        fi
        local proj_cand="$proj_raw"
        if [[ "$proj_cand" != /* ]]; then
            proj_cand="${CALLER_PWD}/${proj_cand}"
        fi
        if [[ ! -d "$proj_cand" ]]; then
            echo "[Flint Studio] ERROR: --project directory does not exist: $proj_raw" >&2
            return 1
        fi
        FLINT_STUDIO_PROJECT="$(cd "$proj_cand" && pwd)"
        export FLINT_STUDIO_PROJECT
    fi
    if [[ -n "${FLINT_STUDIO_PROJECT:-}" && -f "${FLINT_STUDIO_PROJECT}/flint.toml" ]]; then
        validate_project_flint_version "${FLINT_STUDIO_PROJECT}/flint.toml" || return 1
    fi
    if [[ "$is_mcp" -eq 1 ]]; then
        cmd_build studio >&2
        cd "$CALLER_PWD"
    else
        cmd_build studio
        cd "$CALLER_PWD"
    fi
    exec "${ROOT}/build/flint-studio" "$@"
}

cmd_mcp() {
    cmd_studio --mcp-stdio "$@"
}

cmd_doctor() {
    if command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_cli.py" ]]; then
        python3 "${ROOT}/tools/flint_cli.py" doctor "$@"
        return $?
    fi
    echo "============================================================"
    echo " FLINT ENGINE ENVIRONMENT DOCTOR (Pure Mojo 1.3)"
    echo "============================================================"

    # 1. Mojo 1.3 Compiler
    resolve_mojo
    local mojo_ver
    mojo_ver="$("$MOJO_BIN" --version 2>/dev/null || echo "unknown")"
    if [[ "$mojo_ver" == *"1.3"* ]]; then
        echo "  [OK]   Mojo 1.3 toolchain : ${MOJO_BIN} (${mojo_ver})"
    else
        echo "  [WARN] Mojo toolchain     : ${MOJO_BIN} (${mojo_ver} — expected 1.3.x)"
    fi

    # 2. Vulkan Loader & ICDs
    local vk_lib="missing"
    local p
    for p in \
        /usr/lib/x86_64-linux-gnu/libvulkan.so.1 \
        /usr/lib/aarch64-linux-gnu/libvulkan.so.1 \
        /usr/lib64/libvulkan.so.1 \
        /usr/lib/libvulkan.so.1; do
        if [[ -e "$p" ]]; then vk_lib="$p"; break; fi
    done
    if [[ "$vk_lib" == "missing" ]] && command -v ldconfig >/dev/null 2>&1; then
        local ld_hit
        ld_hit="$(ldconfig -p 2>/dev/null | awk '/libvulkan\.so\.1/{print $NF; exit}' || true)"
        [[ -n "$ld_hit" ]] && vk_lib="$ld_hit"
    fi
    local icd_count=0
    local icd_dir
    for icd_dir in /usr/share/vulkan/icd.d /etc/vulkan/icd.d; do
        if [[ -d "$icd_dir" ]]; then
            local c
            c="$(find "$icd_dir" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)"
            icd_count=$((icd_count + c))
        fi
    done
    if [[ "$vk_lib" != "missing" && $icd_count -gt 0 ]]; then
        echo "  [OK]   Vulkan ICD         : ${vk_lib} (${icd_count} ICD manifest(s))"
    else
        echo "  [WARN] Vulkan ICD         : loader=${vk_lib}, manifests=${icd_count} (CPU SimdCanvas fallback active)"
    fi

    # 3. Display Backends (Wayland / X11 / DRM-KMS)
    local disp_notes=()
    if [[ -n "${WAYLAND_DISPLAY:-}" && -n "${XDG_RUNTIME_DIR:-}" && -S "${XDG_RUNTIME_DIR}/${WAYLAND_DISPLAY}" ]]; then
        disp_notes+=("Wayland(${WAYLAND_DISPLAY})")
    fi
    if [[ -n "${DISPLAY:-}" || -d /tmp/.X11-unix ]]; then
        disp_notes+=("X11(${DISPLAY:-socket})")
    fi
    local dri_cards=0
    if [[ -d /dev/dri ]]; then
        dri_cards="$(find /dev/dri -maxdepth 1 -name 'card*' 2>/dev/null | wc -l)"
    fi
    if [[ $dri_cards -gt 0 ]]; then
        disp_notes+=("DRM/KMS(${dri_cards} card(s))")
    fi
    if [[ ${#disp_notes[@]} -gt 0 ]]; then
        echo "  [OK]   Display backends   : ${disp_notes[*]}"
    else
        echo "  [INFO] Display backends   : headless environment (offscreen PNG / Vulkan headless ready)"
    fi

    # 4. Audio Backends (PulseAudio / PipeWire / ALSA)
    local audio_notes=()
    if [[ -n "${PULSE_SERVER:-}" ]] || [[ -n "${XDG_RUNTIME_DIR:-}" && -S "${XDG_RUNTIME_DIR}/pulse/native" ]]; then
        audio_notes+=("PulseAudio")
    fi
    if [[ -n "${XDG_RUNTIME_DIR:-}" && -S "${XDG_RUNTIME_DIR}/pipewire-0" ]]; then
        audio_notes+=("PipeWire")
    fi
    if [[ -d /dev/snd ]] && [[ "$(find /dev/snd -maxdepth 1 -name 'pcm*' 2>/dev/null | wc -l)" -gt 0 ]]; then
        audio_notes+=("ALSA(/dev/snd)")
    fi
    if [[ ${#audio_notes[@]} -gt 0 ]]; then
        echo "  [OK]   Audio backends     : ${audio_notes[*]}"
    else
        echo "  [INFO] Audio backends     : null/offline mixer ready (no live PulseAudio/ALSA socket detected)"
    fi

    # 5. Linux evdev / Gamepad Input
    local ev_total=0
    local ev_readable=0
    if [[ -d /dev/input ]]; then
        local ev
        for ev in /dev/input/event* /dev/input/js*; do
            [[ -e "$ev" ]] || continue
            ev_total=$((ev_total + 1))
            [[ -r "$ev" ]] && ev_readable=$((ev_readable + 1))
        done
    fi
    if [[ $ev_readable -gt 0 ]]; then
        echo "  [OK]   Input (evdev)      : ${ev_readable}/${ev_total} device node(s) directly readable"
    else
        echo "  [INFO] Input (evdev)      : ${ev_total} node(s) (Wayland/X11 seat or systemd-logind handles input)"
    fi

    # 6. Linux inotify Hot-Reload Limits
    local max_watches="unknown"
    local max_inst="unknown"
    [[ -r /proc/sys/fs/inotify/max_user_watches ]] && max_watches="$(cat /proc/sys/fs/inotify/max_user_watches)"
    [[ -r /proc/sys/fs/inotify/max_user_instances ]] && max_inst="$(cat /proc/sys/fs/inotify/max_user_instances)"
    if [[ "$max_watches" =~ ^[0-9]+$ ]] && [[ "$max_watches" -ge 65536 ]]; then
        echo "  [OK]   inotify limits     : max_user_watches=${max_watches}, max_user_instances=${max_inst}"
    else
        echo "  [WARN] inotify limits     : max_user_watches=${max_watches}, max_user_instances=${max_inst} (recommend >= 65536)"
    fi
    echo "============================================================"
}

cmd_cycles() {
    cmd_build cycles
    exec "${ROOT}/build/flint-cycles" "$@"
}

cmd_play() {
    cmd_build spark
    exec "${ROOT}/build/flint-spark" "$@"
}

cmd_play_cinderfall() {
    cmd_build cinderfall
    mkdir -p "${ROOT}/build/shots"
    exec "${ROOT}/build/flint-cinderfall" "$@"
}

cmd_kms() {
    cmd_build kms
    FLINT_BACKEND="${FLINT_BACKEND:-kms}" exec "${ROOT}/build/flint-kms" "$@"
}

cmd_kms3d() {
    cmd_build kms3d
    FLINT_BACKEND="${FLINT_BACKEND:-kms}" exec "${ROOT}/build/flint-kms3d" "$@"
}

# Live preview: keep a program's window open while you edit. Every save of a .mojo file
# (the program's own tree and Flint's src/) rebuilds it in the background; a good build
# replaces the window, a failed one prints the errors and leaves the old window running.
preview_source() {
    case "$1" in
        spark|play) echo "${ROOT}/examples/minimal_spark/main.mojo" ;;
        world)      echo "${ROOT}/examples/open_world/main.mojo" ;;
        studio)     echo "${ROOT}/examples/studio/main.mojo" ;;
        cycles)     echo "${ROOT}/examples/cycles/main.mojo" ;;
        emberwell)  echo "${ROOT}/examples/emberwell/main.mojo" ;;
        cinderfall) echo "${ROOT}/examples/cinderfall/main.mojo" ;;
        *)
            if [[ -d "$1" && -f "$1/main.mojo" ]]; then echo "$(cd "$1" && pwd)/main.mojo"
            elif [[ -d "$1" && -f "$1/src/main.mojo" ]]; then echo "$(cd "$1/src" && pwd)/main.mojo"
            elif [[ -f "$1" ]]; then echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
            fi ;;
    esac
}

cmd_preview() {
    local target="${1:-}"
    if [[ -z "$target" || "$target" == "-h" || "$target" == "--help" ]]; then
        echo "Usage: bash tools/flint.sh preview <spark|world|studio|cycles|emberwell|cinderfall|program.mojo|project_dir> [--release] [-- program args...]"
        echo "  Rebuilds on every .mojo save and swaps the window. -O1 builds; --release uses -O3."
        echo "  Runs windowed (FLINT_WINDOWED=1); Ctrl+C stops the preview and its window."
        return 1
    fi
    shift
    local opt="-O1"
    local args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --release) opt="-O3"; shift ;;
            --) shift; args=("$@"); break ;;
            *) args+=("$1"); shift ;;
        esac
    done
    local src
    src="$(preview_source "$target")"
    if [[ -z "$src" || ! -f "$src" ]]; then
        echo "[Preview] No program at '$target' (a target name, a .mojo file, or a directory with main.mojo / src/main.mojo)." >&2
        return 1
    fi
    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    # A program inside a project (.../src/...) runs from the project root, where its assets live.
    local run_dir="$ROOT"
    local watch_dirs=("${ROOT}/src" "$(dirname "$src")")
    if [[ "$src" == */src/* ]]; then
        run_dir="${src%%/src/*}"
        watch_dirs+=("${run_dir}/src")
    fi
    local name
    name="$(basename "$(dirname "$src")")"
    [[ "$name" == "src" ]] && name="$(basename "$run_dir")"
    mkdir -p "${ROOT}/build/preview"
    local bin="${ROOT}/build/preview/${name}"
    local stamp="${ROOT}/build/preview/.${name}.stamp"
    local child=0

    stop_child() {
        if [[ $child -gt 0 ]] && kill -0 "$child" 2>/dev/null; then
            kill -TERM "$child" 2>/dev/null || true
            for _ in $(seq 30); do kill -0 "$child" 2>/dev/null || break; sleep 0.1; done
            kill -KILL "$child" 2>/dev/null || true
            wait "$child" 2>/dev/null || true
        fi
        child=0
    }
    launch_child() {
        ( cd "$run_dir" && FLINT_WINDOWED="${FLINT_WINDOWED:-1}" exec "$bin" "${args[@]+"${args[@]}"}" ) &
        child=$!
        echo "[Preview] Running ${name} (pid ${child}). Edit and save; Ctrl+C stops."
    }
    rebuild() {
        touch "$stamp"  # edits saved while compiling trigger the next rebuild
        local started=$SECONDS
        local preview_inc=""
        if [[ "$run_dir" != "$ROOT" && -d "${run_dir}/src" ]]; then
            preview_inc="${run_dir}/src"
        fi
        echo "[Preview] Building ${src#${run_dir}/} (${opt}) ..."
        if compile_mojo "$src" "${bin}.next" "$opt" "$preview_inc"; then
            echo "[Preview] Built in $((SECONDS - started)) s."
            stop_child
            if mv -f "${bin}.next" "$bin"; then
                mv -f "${bin}.next.opt" "${bin}.opt" 2>/dev/null || true
                launch_child
            fi
        else
            echo "[Preview] Build failed after $((SECONDS - started)) s; the previous window keeps running. Fix and save again."
        fi
    }
    changed_file() {
        find "${watch_dirs[@]}" -name '*.mojo' -newer "$stamp" \
            ! -path '*/build/*' ! -name 'build_stamp.mojo' -print -quit 2>/dev/null
    }

    trap 'echo; echo "[Preview] Stopping."; stop_child; exit 0' INT TERM
    trap 'stop_child' EXIT  # never leave a window behind, however the preview ends
    echo "[Preview] Watching: ${watch_dirs[*]}"
    rebuild
    while true; do
        sleep 0.5
        if [[ $child -gt 0 ]] && ! kill -0 "$child" 2>/dev/null; then
            wait "$child" 2>/dev/null || true
            child=0
            echo "[Preview] The window closed. Save a file to build and open it again (Ctrl+C to quit)."
        fi
        local hit
        hit="$(changed_file)"
        if [[ -n "$hit" ]]; then
            sleep 0.3  # let an editor finish writing (and catch save-all)
            echo "[Preview] Changed: ${hit#${run_dir}/}"
            rebuild
        fi
    done
}

cmd_world() {
    if [[ "${1:-}" == "--check-recovery" ]]; then
        shift
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        compile_mojo "${ROOT}/examples/open_world/qualify_bridge_recovery.mojo" "${ROOT}/build/flint-bridge-recovery" "-O3"
        "${ROOT}/build/flint-bridge-recovery" "$@"
        return
    fi
    cmd_build world
    mkdir -p "${ROOT}/build/shots"
    exec "${ROOT}/build/flint-world" "$@"
}

cmd_shot() {
    cmd_build spark
    mkdir -p "${ROOT}/build/shots"
    "${ROOT}/build/flint-spark" --shots
}

cmd_character_course() {
    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    local entry=main binary=flint-character-course
    if [[ "${1:-}" == "--recovery-bench" ]]; then
        shift
        entry=recovery_bench
        binary=flint-recovery-bench
    fi
    compile_mojo "${ROOT}/examples/character_course/${entry}.mojo" "${ROOT}/build/${binary}" "-O3" "${ROOT}/examples/character_course"
    "${ROOT}/build/${binary}" "$@"
}

cmd_relay() {
    cmd_build relay
    exec "${ROOT}/build/flint-relay" "$@"
}

verify_physics_detmath_trig() {
    # Enforces zero `std.math` transcendental trig imports (`sin`/`cos`/`tan`/`asin`/`acos`/`atan`/`atan2`)
    # inside `src/flint/physics/` so lockstep physics stays 100% on `flint.core.detmath` (#021, #027).
    local physics_dir="${1:-${ROOT}/src/flint/physics}"
    if [[ ! -d "$physics_dir" ]]; then
        echo "[Flint Gate] ERROR: physics directory not found: ${physics_dir}" >&2
        return 1
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] WARN: python3 unavailable; skipping std.math trig audit." >&2
        return 0
    fi
    python3 - "$physics_dir" <<'PY'
import pathlib, re, sys

phys_dir = pathlib.Path(sys.argv[1]).resolve()
TRIG_SYMS = frozenset({"sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh"})
STRIP_RE = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|#[^\n]*'
)
FROM_MATH_RE = re.compile(r"^[ \t]*from[ \t]+std\.math[ \t]+import[ \t]+(.+)$")

violations = []
for mojo_f in sorted(phys_dir.rglob("*.mojo")):
    text = mojo_f.read_text(encoding="utf-8", errors="replace")
    cleaned = STRIP_RE.sub(lambda m: "\n" * m.group(0).count("\n") if "\n" in m.group(0) else "", text)
    lines = cleaned.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped.startswith("from std.math import"):
            i += 1
            continue
        start_ln = i + 1
        stmt = line
        open_parens = stmt.count("(") - stmt.count(")")
        while (open_parens > 0 or stmt.rstrip().endswith("\\")) and i + 1 < n:
            if stmt.rstrip().endswith("\\"):
                stmt = stmt.rstrip()[:-1] + " "
            i += 1
            stmt += " " + lines[i].strip()
            open_parens = stmt.count("(") - stmt.count(")")
        m = FROM_MATH_RE.match(stmt)
        if m:
            rhs = m.group(1).strip().strip("()")
            found = []
            for part in rhs.split(","):
                tok = part.strip()
                if " as " in tok:
                    tok = tok.split(" as ", 1)[0].strip()
                if tok in TRIG_SYMS:
                    found.append(tok)
            if found:
                rel = mojo_f.relative_to(phys_dir).as_posix()
                violations.append(f"{rel}:{start_ln}: disallowed std.math trig import ({', '.join(sorted(found))}) — use flint.core.detmath")
        i += 1

if violations:
    for v in violations:
        sys.stderr.write(f"[Flint Gate] ERROR: {v}\n")
    sys.exit(1)
print(f"[Flint Gate] Physics detmath trig audit OK ({phys_dir})")
PY
}

cmd_gate() {
    export FLINT_GATE_ACTIVE=1
    _flint_auto_prune_mojo_cache
    echo "============================================================"
    echo " FLINT ENGINE STANDALONE VERIFICATION GATE"
    echo "============================================================"
    cmd_sync --verify
    verify_no_orphan_tests
    verify_physics_detmath_trig "${ROOT}/src/flint/physics"
    if [[ -f "${ROOT}/tools/gen_sketch_bridge.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Verifying Stage3D <-> guest bridge & signature parity (tools/gen_sketch_bridge.py --check)..."
        python3 "${ROOT}/tools/gen_sketch_bridge.py" --check
    fi
    # Intentional opt-in ML-interop bridge allowlist (non-ML core modules outside this list MUST NOT import flint.ml):
    #   - src/flint/procedural/sdf_gpu.mojo     (GPU SDF interop via flint.ml.gpu / vk_interop)
    #   - src/flint/anim/facial.mojo            (Audio2Face blendshape driver bridge)
    #   - src/flint/anim/skin_cleanup.mojo      (UniRig voxel geodesic skinning helper)
    #   - src/flint/anim/rig_pipe.mojo          (MakeItAnimatable / UniRig auto-rigging pipeline)
    #   - src/flint/audio/formant_tts/api.mojo  (G2P grapheme-to-phoneme bridge)
    #   - The two exact Kokoro speech-provider imports in the audio plugin.
    echo "[Flint Gate] Verifying zero unauthorized flint.ml imports in non-ML core subsystems..."
    local ml_leaks=""
    ml_leaks="$(grep -rnE '^[[:space:]]*(from|import)[[:space:]]+flint\.ml\b' \
        "${ROOT}/src/flint/anim" \
        "${ROOT}/src/flint/procedural" \
        "${ROOT}/src/flint/gameplay" \
        "${ROOT}/src/flint/traversal" \
        "${ROOT}/src/flint/physics" \
        "${ROOT}/src/flint/audio" \
        "${ROOT}/src/flint/wasm" \
        "${ROOT}/src/flint/net" \
        "${ROOT}/src/flint/nav" 2>/dev/null \
        | sed "s|^${ROOT}/||" \
        | grep -vE '^src/flint/audio/plugin\.mojo:[0-9]+:from flint\.ml\.(kokoro import KokoroTTS|phonemize import G2P)$' \
        | grep -vE '^(src/flint/procedural/sdf_gpu\.mojo|src/flint/anim/facial\.mojo|src/flint/anim/skin_cleanup\.mojo|src/flint/anim/rig_pipe\.mojo|src/flint/audio/formant_tts/api\.mojo):' || true)"
    if [[ -n "$ml_leaks" ]]; then
        echo "$ml_leaks" >&2
        echo "[Flint Gate] ERROR: Disallowed flint.ml import found in non-ML subsystem!" >&2
        return 1
    fi
    if [[ -f "${ROOT}/tools/test_web_dx_publish.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Running tools/test_web_dx_publish.py..."
        python3 -m unittest "${ROOT}/tools/test_web_dx_publish.py"
    fi
    if [[ -f "${ROOT}/tools/test_bet_g_webgpu.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Running tools/test_bet_g_webgpu.py..."
        python3 -m unittest "${ROOT}/tools/test_bet_g_webgpu.py"
    fi
    if [[ -f "${ROOT}/tools/test_flint_bench.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Running tools/test_flint_bench.py..."
        python3 -m unittest "${ROOT}/tools/test_flint_bench.py"
    fi
    if [[ -f "${ROOT}/tools/test_bet_k_forge.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Running tools/test_bet_k_forge.py..."
        python3 -m unittest "${ROOT}/tools/test_bet_k_forge.py"
    fi
    if [[ -f "${ROOT}/tools/test_flint_pkg.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Running tools/test_flint_pkg.py..."
        python3 -m unittest "${ROOT}/tools/test_flint_pkg.py"
    fi
    if [[ -f "${ROOT}/tools/test_flint_v6_cli_ci.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Running tools/test_flint_v6_cli_ci.py..."
        python3 "${ROOT}/tools/test_flint_v6_cli_ci.py"
    fi
    if [[ -f "${ROOT}/examples/art_gallery/build.sh" ]]; then
        echo "[Flint Gate] Syntax-checking examples/art_gallery/build.sh..."
        bash -n "${ROOT}/examples/art_gallery/build.sh"
    fi
    if [[ -f "${ROOT}/tools/sketch_live.py" ]] && command -v python3 >/dev/null 2>&1; then
        echo "[Flint Gate] Syntax-checking tools/sketch_live.py..."
        python3 -m py_compile "${ROOT}/tools/sketch_live.py"
    fi
    if command -v node >/dev/null 2>&1; then
        echo "[Flint Gate] Syntax-checking Wave 3B WebGPU/Forge JS modules..."
        node --check "${ROOT}/tools/sketch_webgpu_compute.js"
        node --check "${ROOT}/tools/flint_forge/forge.js"
        echo "[Flint Gate] Syntax-checking all JS/MJS assets across tools/ and examples/..."
        local js_file
        while IFS= read -r js_file; do
            [[ -n "$js_file" ]] || continue
            node --check "$js_file"
        done < <(find "${ROOT}/tools" "${ROOT}/examples" -maxdepth 4 \( -name '*.js' -o -name '*.mjs' \) | sort)
    fi
    # With a GPU on this machine, GPU-only test blocks must run, not print SKIP and pass.
    if [[ -z "${FLINT_REQUIRE_GPU:-}" ]] && gpu_present; then
        export FLINT_REQUIRE_GPU=1
    fi
    echo "[Flint Gate] FLINT_REQUIRE_GPU=${FLINT_REQUIRE_GPU:-0}"
    # Explicitly verify sketch_host, 01_hello_stage, and relay compile cleanly under --Werror
    # so broken stage/net merges fail fast before the full build.
    cmd_build sketch_host
    cmd_build sketch_01
    cmd_build relay
    [[ -x "${ROOT}/build/flint-sketch-host" ]] || { echo "[Flint Gate] ERROR: build/flint-sketch-host was not built" >&2; return 1; }
    [[ -x "${ROOT}/build/flint-sketch-01" ]] || { echo "[Flint Gate] ERROR: build/flint-sketch-01 was not built" >&2; return 1; }
    [[ -x "${ROOT}/build/flint-relay" ]] || { echo "[Flint Gate] ERROR: build/flint-relay was not built" >&2; return 1; }
    echo "[Flint Gate] Live-CLI check: flint-relay --udp-port 0 --ws-port 0 --ws-bridge --max-ticks 5..."
    "${ROOT}/build/flint-relay" --udp-port 0 --ws-port 0 --ws-bridge --max-ticks 5
    cmd_build all
    compile_mojo "${ROOT}/tools/render_sequence.mojo" "${ROOT}/build/flint-render-sequence"
    compile_mojo "${ROOT}/tools/unrender_tool.mojo" "${ROOT}/build/flint-unrender"
    [[ -x "${ROOT}/build/flint-unrender" ]] || { echo "[Flint Gate] ERROR: build/flint-unrender was not built" >&2; return 1; }
    "${ROOT}/build/flint-unrender" --help >/dev/null
    python3 "${ROOT}/tools/test_render_sequence.py"
    python3 "${ROOT}/tools/test_model_workshop.py"
    python3 "${ROOT}/tests/test_studio_model_workshop.py" "${ROOT}/build/flint-studio"
    local w2_suite
    for w2_suite in \
        test_flint_v5_bet_w2a_studio \
        test_flint_v5_bet_w2b_render_maxgpu \
        test_flint_v5_bet_w2c_web_net \
        test_flint_v5_bet_w2d_pcg_game_audio \
        test_flint_v5_bet_i_studio_decks \
        test_flint_v5_bet_j_2dgs_diff_gpu \
        test_flint_v5_bet_k_webgpu_cinema \
        test_flint_v5_bet_l_cinderfall_pkg \
        test_flint_v5_formframe_pipeline \
        test_flint_v5_direct3d_v3; do
        [[ -x "${ROOT}/build/v5/${w2_suite}" ]] || { echo "[Flint Gate] ERROR: Live-Runtime suite build/v5/${w2_suite} missing from cmd_build all" >&2; return 1; }
    done
    [[ -x "${ROOT}/build/flint-cinderfall" ]] || { echo "[Flint Gate] ERROR: build/flint-cinderfall was not built" >&2; return 1; }
    "${ROOT}/build/flint-test"
    "${ROOT}/build/flint-embedded-ide-test"
    "${ROOT}/build/flint-hygiene-cooker-test"
    "${ROOT}/build/flint-v6-quick-wins-test"
    "${ROOT}/build/flint-v6-build-dx-ci-test"
    "${ROOT}/build/flint-v6-render-spine-test"
    "${ROOT}/build/flint-v6-core-ecs-wasm-test"
    "${ROOT}/build/flint-v6-wasm-jit-test"
    "${ROOT}/build/flint-wasm-jit-metering-test"
    "${ROOT}/build/flint-wasm-jit-rows-test"
    "${ROOT}/build/flint-arm64-sign-test"
    "${ROOT}/build/flint-jit-linux-test"
    "${ROOT}/build/flint-particle-prediction-test"
    "${ROOT}/build/flint-v6-v34-vertical-slice-test"
    "${ROOT}/build/flint-v6-w1-render-vfx-test"
    "${ROOT}/build/flint-v6-w2-platforms-webgpu-test"
    "${ROOT}/build/flint-v6-w2-studio-ui-i18n-test"
    "${ROOT}/build/flint-v6-w2-content-cad-ml-test"
    "${ROOT}/build/flint-v6-w2-physics-rl-ai-test"
    "${ROOT}/build/flint-v6-w2-character-anim-test"
    "${ROOT}/build/flint-v6-w3-audio-voip-synth-test"
    "${ROOT}/build/flint-v6-w3-worlds-3dtiles-test"
    "${ROOT}/build/flint-v6-w3-netcode-crossplay-test"
    "${ROOT}/build/flint-v6-w4-assets-proc-media-test"
    "${ROOT}/build/flint-v6-w5-net-gameplay-ui-test"
    run_cad_v6_suites
    "${ROOT}/build/flint-v11g-studio-hardening-test"
    "${ROOT}/build/flint-v11g-media-and-ui-test"
    bash "${ROOT}/tests/test_studio_ide.sh"
    bash "${ROOT}/tests/test_studio_profile_compare.sh"
    build_studio_suites
    run_studio_suites
    build_and_run_studio_o3_suite
    # Standalone motion-editor retired (#107); integrated Timeline panel covered by Studio suites.
    # Render all showcase & Studio headless shots before E2E and FLIP checks.
    mkdir -p "${ROOT}/build/shots"
    # Replay the reference telemetry through the same HUD used for live readings.
    "${ROOT}/build/flint-spark" --shots --profiler-sample-us 91 205 \
        --memory-sample "${ROOT}/tests/fixtures/spark_memory_sample.json"
    "${ROOT}/build/flint-world" --shots
    "${ROOT}/build/flint-studio" --headless-smoke --out "${ROOT}/build/shots/flint_studio_smoke.png"
    "${ROOT}/build/flint-studio" --shots
    rm -f "${ROOT}/build/shots/emberwell.png"
    "${ROOT}/build/flint-emberwell" --headless-smoke --out "${ROOT}/build/shots/emberwell.png"
    [[ -s "${ROOT}/build/shots/emberwell.png" ]] || { echo "[Flint Gate] ERROR: emberwell did not write non-empty build/shots/emberwell.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/cinderfall_keep.png"
    "${ROOT}/build/flint-cinderfall" --shots --out "${ROOT}/build/shots/cinderfall_keep.png"
    [[ -s "${ROOT}/build/shots/cinderfall_keep.png" ]] || { echo "[Flint Gate] ERROR: cinderfall did not write non-empty build/shots/cinderfall_keep.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p1_hello_stage.png"
    "${ROOT}/build/flint-sketch-01" --shots --out "${ROOT}/build/shots/p1_hello_stage.png"
    [[ -s "${ROOT}/build/shots/p1_hello_stage.png" ]] || { echo "[Flint Gate] ERROR: 01_hello_stage did not write non-empty build/shots/p1_hello_stage.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p2_landscape_arch.png"
    "${ROOT}/build/flint-sketch-02" --shots --out "${ROOT}/build/shots/p2_landscape_arch.png"
    [[ -s "${ROOT}/build/shots/p2_landscape_arch.png" ]] || { echo "[Flint Gate] ERROR: 02_landscape_arch did not write non-empty build/shots/p2_landscape_arch.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p3_procedural_materials.png"
    "${ROOT}/build/flint-sketch-03" --shots --out "${ROOT}/build/shots/p3_procedural_materials.png"
    [[ -s "${ROOT}/build/shots/p3_procedural_materials.png" ]] || { echo "[Flint Gate] ERROR: 03_procedural_materials did not write non-empty build/shots/p3_procedural_materials.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p5_04_neon_rain_alley.png"
    "${ROOT}/build/flint-sketch-04" --shots --out "${ROOT}/build/shots/p5_04_neon_rain_alley.png"
    [[ -s "${ROOT}/build/shots/p5_04_neon_rain_alley.png" ]] || { echo "[Flint Gate] ERROR: 04_neon_rain_alley did not write non-empty build/shots/p5_04_neon_rain_alley.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p5_05_crystal_cavern.png"
    "${ROOT}/build/flint-sketch-05" --shots --out "${ROOT}/build/shots/p5_05_crystal_cavern.png"
    [[ -s "${ROOT}/build/shots/p5_05_crystal_cavern.png" ]] || { echo "[Flint Gate] ERROR: 05_crystal_cavern did not write non-empty build/shots/p5_05_crystal_cavern.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p5_06_toon_island_diorama.png"
    "${ROOT}/build/flint-sketch-06" --shots --out "${ROOT}/build/shots/p5_06_toon_island_diorama.png"
    [[ -s "${ROOT}/build/shots/p5_06_toon_island_diorama.png" ]] || { echo "[Flint Gate] ERROR: 06_toon_island_diorama did not write non-empty build/shots/p5_06_toon_island_diorama.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p5_07_surface_shader_gallery.png"
    "${ROOT}/build/flint-sketch-07" --shots --out "${ROOT}/build/shots/p5_07_surface_shader_gallery.png"
    [[ -s "${ROOT}/build/shots/p5_07_surface_shader_gallery.png" ]] || { echo "[Flint Gate] ERROR: 07_surface_shader_gallery did not write non-empty build/shots/p5_07_surface_shader_gallery.png" >&2; return 1; }
    rm -f "${ROOT}/build/shots/p5_09_living_worlds.png"
    "${ROOT}/build/flint-sketch-09" --shots --out "${ROOT}/build/shots/p5_09_living_worlds.png"
    [[ -s "${ROOT}/build/shots/p5_09_living_worlds.png" ]] || { echo "[Flint Gate] ERROR: 09_living_worlds did not write non-empty build/shots/p5_09_living_worlds.png" >&2; return 1; }
    "${ROOT}/build/flint-e2e"
    "${ROOT}/build/flint-cycles-test"
    run_v5_suites
    cmd_character_course --capture
    cmd_character_course --recovery-bench --check
    cmd_world --check-recovery
    echo "[Flint Gate] Running Studio E2E suite (tests/e2e_studio)..."
    run_studio_e2e
    cmd_lab all
    echo "[Flint Gate] Running golden-frame FLIP and perf_history p99 verification..."
    compile_mojo "${ROOT}/tools/gate_verify.mojo" "${ROOT}/build/flint-gate-verify" "-O3"
    "${ROOT}/build/flint-gate-verify"

    echo "============================================================"
    echo " [PASS] FLINT GATE PASSED (100% Standalone + Zero Warnings)"
    echo "============================================================"
}

profile_names() {
    [[ -f "$CALLER_PWD/flint.toml" ]] || return 0
    sed -nE 's/^[[:space:]]*\[build_profiles\.([a-zA-Z0-9_-]+)\][[:space:]]*(#.*)?$/\1/p' "$CALLER_PWD/flint.toml"
}

request_capture() (
    local path="$1"
    [[ -f "$path.ready" ]] || { echo "No listening development game at $path" >&2; return 1; }
    local request token i
    if [[ -f "$path.lock" ]] && flock -n "$path.lock" true; then
        echo "The development game has stopped" >&2
        return 1
    fi
    exec 8>"$path.client.lock"
    flock -n 8 || { echo "Another Studio client is capturing this session" >&2; return 1; }
    request="$(mktemp -- "$path.request.XXXXXX")"
    token="$(basename -- "$request")"
    printf '%s' "$token" > "$request"
    if ! ln -- "$request" "$path.request" 2>/dev/null; then
        rm -f -- "$request"
        echo "Capture already requested" >&2
        return 1
    fi
    rm -f -- "$request"
    for ((i=0; i<1200; i++)); do
        if [[ -s "$path.done" && "$(cat -- "$path.done")" == "$token" && ! -e "$path.request" && -s "$path" ]]; then
            echo "Capture saved: $path"
            return 0
        fi
        [[ -f "$path.ready" ]] || { echo "Game closed before capture completed" >&2; return 1; }
        sleep 0.1
    done
    if [[ -f "$path.request" && "$(cat -- "$path.request")" == "$token" ]]; then
        rm -f -- "$path.request"
    fi
    echo "Capture timed out waiting for the game at $path" >&2
    return 1
)

remote_capture() (
    set -euo pipefail
    local host="$1" remote_file="$2" local_file="$3" temp
    temp="$(mktemp -- "$local_file.partial.XXXXXX")"
    trap 'rm -f -- "$temp"' EXIT
    # The device needs Bash and the running development build. All user paths are shell-quoted.
    {
        printf '%s\n' 'set -euo pipefail'
        declare -f request_capture
        printf 'request_capture %q >&2\ncat -- %q\n' "$remote_file" "$remote_file"
    } | ssh -T -- "$host" bash -s > "$temp"
    [[ -s "$temp" ]] || return 1
    mv -f -- "$temp" "$local_file"
    echo "Downloaded trace: $local_file"
)

# Index split debug files by the installed (stripped) ELF's exact SHA-256.
archive_package_symbols() (
    local elf="$1" archive="$2" mode="${3:-exec}" stage sha
    stage="$(mktemp -- "$archive/.flint-symbols-XXXXXX")" || return 1
    trap 'rm -f -- "$stage"' EXIT
    objcopy --only-keep-debug "$elf" "$stage" || return 1
    chmod 0600 -- "$stage" || return 1
    if [[ "$mode" == "shared" ]]; then
        objcopy --strip-unneeded "$elf" || return 1
    else
        objcopy --strip-all "$elf" || return 1
    fi
    sha="$(sha256sum -- "$elf" | cut -d' ' -f1)" || return 1
    mv -f -- "$stage" "$archive/$sha.debug"
)

report_elf_size_budget() {
    local elf="$1"
    local max_mb="${2:-${FLINT_MAX_BINARY_MB:-128}}"
    local strict="${3:-${FLINT_STRICT_BINARY_BUDGET:-0}}"
    local max_text_mb="${4:-${FLINT_MAX_TEXT_MB:-64}}"
    local max_rodata_mb="${5:-${FLINT_MAX_RODATA_MB:-32}}"
    [[ -f "$elf" ]] || return 0
    local bytes
    bytes="$(stat -c%s "$elf" 2>/dev/null || wc -c < "$elf")"
    local mb_text
    mb_text="$(awk -v b="$bytes" 'BEGIN { printf "%.2f", b / (1024 * 1024) }')"
    local text_bytes=0 rodata_bytes=0
    if command -v size >/dev/null 2>&1; then
        local sec_out
        sec_out="$(size -A "$elf" 2>/dev/null | awk '
            $1 == ".text" { t = $2 }
            $1 == ".rodata" { r = $2 }
            END { printf "%d %d", t + 0, r + 0 }
        ' || echo "0 0")"
        read -r text_bytes rodata_bytes <<<"$sec_out"
    elif command -v readelf >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
        local sec_out
        sec_out="$(readelf -S -W "$elf" 2>/dev/null | python3 -c '
import re, sys
t = r = 0
for line in sys.stdin:
    m = re.search(r"\]\s+(\.text|\.rodata)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", line)
    if m:
        sz = int(m.group(2), 16)
        if m.group(1) == ".text": t = sz
        elif m.group(1) == ".rodata": r = sz
print(t, r)
' || echo "0 0")"
        read -r text_bytes rodata_bytes <<<"$sec_out"
    fi
    local text_mb rodata_mb
    text_mb="$(awk -v b="$text_bytes" 'BEGIN { printf "%.2f", b / (1024 * 1024) }')"
    rodata_mb="$(awk -v b="$rodata_bytes" 'BEGIN { printf "%.2f", b / (1024 * 1024) }')"
    echo "[Flint Package] ELF binary size: ${mb_text} MiB (budget: ${max_mb} MiB) | .text=${text_mb} MiB (cap: ${max_text_mb} MiB) | .rodata=${rodata_mb} MiB (cap: ${max_rodata_mb} MiB) -> $(basename "$elf")"
    if command -v size >/dev/null 2>&1; then
        size "$elf" 2>/dev/null | sed 's/^/[Flint Package]   /' || true
    fi
    local max_bytes=$(( max_mb * 1024 * 1024 ))
    local max_text_bytes=$(( max_text_mb * 1024 * 1024 ))
    local max_rodata_bytes=$(( max_rodata_mb * 1024 * 1024 ))
    local failed=0
    if (( bytes > max_bytes )); then
        if [[ "$strict" == "1" ]]; then
            echo "[Flint Package] ERROR: ELF binary size ${mb_text} MiB exceeds budget of ${max_mb} MiB ($(basename "$elf"))." >&2
            failed=1
        else
            echo "[Flint Package] WARN: ELF binary size ${mb_text} MiB exceeds soft budget of ${max_mb} MiB (set FLINT_STRICT_BINARY_BUDGET=1 to enforce)." >&2
        fi
    fi
    if (( text_bytes > max_text_bytes )); then
        if [[ "$strict" == "1" ]]; then
            echo "[Flint Package] ERROR: ELF .text section ${text_mb} MiB exceeds cap of ${max_text_mb} MiB ($(basename "$elf"))." >&2
            failed=1
        else
            echo "[Flint Package] WARN: ELF .text section ${text_mb} MiB exceeds soft cap of ${max_text_mb} MiB (set FLINT_STRICT_BINARY_BUDGET=1 to enforce)." >&2
        fi
    fi
    if (( rodata_bytes > max_rodata_bytes )); then
        if [[ "$strict" == "1" ]]; then
            echo "[Flint Package] ERROR: ELF .rodata section ${rodata_mb} MiB exceeds cap of ${max_rodata_mb} MiB ($(basename "$elf"))." >&2
            failed=1
        else
            echo "[Flint Package] WARN: ELF .rodata section ${rodata_mb} MiB exceeds soft cap of ${max_rodata_mb} MiB (set FLINT_STRICT_BINARY_BUDGET=1 to enforce)." >&2
        fi
    fi
    return "$failed"
}

cmd_package() {
    local out_dir=""
    local target=""
    local assets_dir=""
    local assets_explicit=0
    local proj_name=""
    local loose_assets=0 profile="" platform=linux opt=-O3 symbols_dir="" line_tables=0
    local strip_release=1 max_binary_mb="${FLINT_MAX_BINARY_MB:-128}" strict_budget="${FLINT_STRICT_BINARY_BUDGET:-0}"
    local profile_section=""
    local mobile_dry_run=0 mobile_pkg_id="" mobile_bundle_id="" mobile_abi="arm64-v8a" mobile_json=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help)
                echo "Usage: bash tools/flint.sh package [out_dir] [--profile NAME | --list-profiles] [--out <dir>] [--target <spark|world|studio|cycles|kms|kms3d|android-apk|ios-ipa|path.mojo>] [--assets <dir>] [--name <name>] [--loose-assets] [--symbols <private-dir>] [--no-strip] [--max-binary-mb <N>] [--dry-run] [--package-id <id>] [--bundle-id <id>] [--abi <abi>] [--json]"
                echo "  Builds a self-contained stripped release bundle (bin/, lib/, assets.flpk, flint.toml, MANIFEST.txt, run.sh),"
                echo "  or stages/bundles mobile targets (--target android-apk | --target ios-ipa)."
                return 0
                ;;
            --dry-run)
                mobile_dry_run=1; shift ;;
            --json)
                mobile_json=1; shift ;;
            --package-id)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --package-id requires an argument." >&2; return 1; }
                mobile_pkg_id="$2"; shift 2 ;;
            --package-id=*)
                mobile_pkg_id="${1#--package-id=}"; shift ;;
            --bundle-id)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --bundle-id requires an argument." >&2; return 1; }
                mobile_bundle_id="$2"; shift 2 ;;
            --bundle-id=*)
                mobile_bundle_id="${1#--bundle-id=}"; shift ;;
            --abi)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --abi requires an argument." >&2; return 1; }
                mobile_abi="$2"; shift 2 ;;
            --abi=*)
                mobile_abi="${1#--abi=}"; shift ;;
            --no-strip)
                strip_release=0; shift ;;
            --max-binary-mb)
                [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || { echo "--max-binary-mb requires an integer MiB limit" >&2; return 1; }
                max_binary_mb="$2"; strict_budget=1; shift 2 ;;
            --symbols)
                [[ $# -ge 2 && -n "$2" ]] || { echo "--symbols requires a directory" >&2; return 1; }
                symbols_dir="$2"; shift 2 ;;
            --list-profiles) profile_names; return ;;
            --profile)
                [[ $# -ge 2 && "$2" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Expected a build profile name" >&2; return 1; }
                profile="$2"; shift 2 ;;
            --out)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --out requires a directory argument." >&2; return 1; }
                out_dir="$2"; shift 2 ;;
            --out=*)
                out_dir="${1#--out=}"; shift ;;
            --target)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --target requires an argument." >&2; return 1; }
                target="$2"; shift 2 ;;
            --target=*)
                target="${1#--target=}"; shift ;;
            --assets)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --assets requires a directory argument." >&2; return 1; }
                assets_dir="$2"; assets_explicit=1; shift 2 ;;
            --assets=*)
                assets_dir="${1#--assets=}"; assets_explicit=1; shift ;;
            --name)
                [[ $# -ge 2 ]] || { echo "[Flint Package] ERROR: --name requires a name argument." >&2; return 1; }
                proj_name="$2"; shift 2 ;;
            --name=*)
                proj_name="${1#--name=}"; shift ;;
            --loose-assets)
                loose_assets=1; shift ;;
            -*)
                echo "[Flint Package] ERROR: Unknown option: $1" >&2
                return 1
                ;;
            *)
                if [[ -z "$target" && ( "$1" == "android-apk" || "$1" == "ios-ipa" ) ]]; then
                    target="$1"
                    shift
                elif [[ -z "$out_dir" ]]; then
                    out_dir="$1"
                    shift
                else
                    echo "[Flint Package] ERROR: Unexpected argument: $1" >&2
                    return 1
                fi
                ;;
        esac
    done

    if [[ -n "$profile" ]]; then
        profile_section="build_profiles.$profile"
        local manifest="$CALLER_PWD/flint.toml"
        platform="$(read_flint_toml_value "$manifest" "$profile_section" platform)" || { echo "Missing platform for profile $profile" >&2; return 1; }
        opt="-$(read_flint_toml_value "$manifest" "$profile_section" optimization || echo O3)"
        local loose
        loose="$(read_flint_toml_value "$manifest" "$profile_section" loose_assets || echo false)"
        [[ "$opt" =~ ^-O[0-3]$ && "$loose" =~ ^(true|false)$ ]] || { echo "Invalid optimization or loose_assets in $profile" >&2; return 1; }
        [[ "$loose" == false ]] || loose_assets=1
        case "$platform" in
            linux|windows-wsl2|windows|macos|android-apk|ios-ipa) ;;
            *) echo "Unsupported build platform: $platform" >&2; return 1 ;;
        esac
        [[ -z "$target" ]] || { echo "Project profiles use the project entry" >&2; return 1; }
        [[ -n "$out_dir" ]] || out_dir="$CALLER_PWD/build/packages/$profile"
        if [[ "$platform" == "android-apk" || "$platform" == "ios-ipa" ]]; then
            target="$platform"
        fi
    fi

    # Fail-closed host-OS guard (#036): never wrap a host Linux ELF inside a `.exe` or `.app` bundle.
    local host_os="${FLINT_PACKAGE_HOST_OS_OVERRIDE:-$(uname -s)}"
    if [[ "$platform" == "windows" ]]; then
        case "$host_os" in
            MINGW*|MSYS*|CYGWIN*|Windows_NT*) ;;
            *)
                echo "[Flint Package] ERROR: Cannot package native Windows bundle (--profile ${profile:-windows}, platform=windows) on host OS '${host_os}'." >&2
                echo "  Refusing to wrap a host ${host_os} binary inside .exe. Run on Windows (MINGW/MSYS2/Git Bash), use --profile windows-wsl2 for a WSL2 source kit, or run 'flint publish windows' with a prebuilt .exe." >&2
                return 1
                ;;
        esac
    elif [[ "$platform" == "macos" ]]; then
        case "$host_os" in
            Darwin*) ;;
            *)
                echo "[Flint Package] ERROR: Cannot package native macOS .app bundle (--profile ${profile:-macos}, platform=macos) on host OS '${host_os}'." >&2
                echo "  Refusing to wrap a host ${host_os} binary inside .app. Run on macOS (Darwin), or run 'flint publish macos' with a prebuilt Mach-O binary." >&2
                return 1
                ;;
        esac
    fi

    if [[ "$target" == "android-apk" || "$target" == "ios-ipa" ]]; then
        local m_args=("${ROOT}/tools/flint_pkg.py" "$target" "--project" "$CALLER_PWD")
        if [[ -n "$out_dir" ]]; then
            [[ "$out_dir" == /* ]] || out_dir="${CALLER_PWD}/${out_dir}"
            m_args+=("--out" "$out_dir")
        fi
        [[ -n "$proj_name" ]] && m_args+=("--name" "$proj_name")
        if [[ -n "$assets_dir" ]]; then
            [[ "$assets_dir" == /* ]] || assets_dir="${CALLER_PWD}/${assets_dir}"
            m_args+=("--assets" "$assets_dir")
        fi
        if [[ "$target" == "android-apk" ]]; then
            [[ -n "$mobile_pkg_id" ]] && m_args+=("--package-id" "$mobile_pkg_id")
            [[ -n "$mobile_abi" ]] && m_args+=("--abi" "$mobile_abi")
        else
            [[ -n "$mobile_bundle_id" ]] && m_args+=("--bundle-id" "$mobile_bundle_id")
        fi
        [[ "$mobile_dry_run" -eq 1 ]] && m_args+=("--dry-run")
        [[ "$mobile_json" -eq 1 ]] && m_args+=("--json")
        python3 "${m_args[@]}"
        return $?
    fi

    if [[ -n "$assets_dir" && "$assets_dir" != /* ]]; then
        assets_dir="${CALLER_PWD}/${assets_dir}"
    fi
    if [[ "$assets_explicit" -eq 1 && ( -z "$assets_dir" || ! -d "$assets_dir" ) ]]; then
        echo "[Flint Package] ERROR: --assets directory not found: ${assets_dir:-<empty>}" >&2
        return 1
    fi

    resolve_mojo
    write_build_stamp "$MOJO_BIN" --check-dirty

    local mode="engine"
    local src=""
    local extra_inc=""
    local proj_version="0.1.0"
    local build_bin=""
    local eff_werror="${FLINT_WERROR:-1}"
    local eff_det_fp="${FLINT_DETERMINISTIC_FP:-1}"
    local pack_output_name="assets.flpk"

    if [[ -z "$target" && -f "${CALLER_PWD}/flint.toml" ]]; then
        mode="project"
        local toml_file="${CALLER_PWD}/flint.toml"
        validate_project_flint_version "$toml_file" || return 1
        local toml_name toml_ver toml_entry toml_werror toml_det_fp toml_pack
        toml_name="$(read_flint_toml_value "$toml_file" "project" "name" || true)"
        toml_ver="$(read_flint_toml_value "$toml_file" "project" "version" || true)"
        toml_entry="$(read_flint_toml_value "$toml_file" "project" "entry" || true)"
        toml_werror="$(read_flint_toml_value "$toml_file" "engine" "werror" || echo "true")"
        toml_det_fp="$(read_flint_toml_value "$toml_file" "engine" "deterministic_fp" || echo "true")"
        toml_pack="$(read_flint_toml_value "$toml_file" "assets" "pack_output" 1 || true)"
        [[ -z "$toml_pack" ]] && toml_pack="$(read_flint_toml_value "$toml_file" "project" "pak_path" 1 || true)"
        [[ -z "$toml_pack" ]] && toml_pack="$(read_flint_toml_value "$toml_file" "assets" "pak_path" 1 || true)"

        [[ -z "$proj_name" ]] && proj_name="${toml_name:-$(basename "$CALLER_PWD")}"
        [[ -n "$toml_ver" ]] && proj_version="$toml_ver"
        local entry_rel="${toml_entry:-src/main.mojo}"
        if [[ "$entry_rel" == /* ]]; then
            src="$entry_rel"
        else
            src="${CALLER_PWD}/${entry_rel}"
        fi
        if [[ -d "${CALLER_PWD}/src" ]]; then
            extra_inc="${CALLER_PWD}/src"
            [[ "$extra_inc" == "${ROOT}/"* ]] && extra_inc="${extra_inc#${ROOT}/}"
        fi
        [[ "$toml_werror" == "false" ]] && eff_werror="0"
        [[ "$toml_det_fp" == "false" ]] && eff_det_fp="0"
        if [[ -n "$toml_pack" ]]; then
            pack_output_name="$(basename "$toml_pack")"
            [[ -z "$pack_output_name" ]] && pack_output_name="assets.flpk"
        fi
        build_bin="${CALLER_PWD}/build/${proj_name}"
        [[ -z "$profile" ]] || build_bin="${CALLER_PWD}/build/profile-bin/$profile/${proj_name}"
        if [[ -z "$assets_dir" && -d "${CALLER_PWD}/assets" ]]; then
            assets_dir="${CALLER_PWD}/assets"
        fi
    else
        target="${target:-spark}"
        local default_name=""
        case "$target" in
            spark)  src="${ROOT}/examples/minimal_spark/main.mojo"; default_name="flint-spark" ;;
            world)  src="${ROOT}/examples/open_world/main.mojo"; default_name="flint-world" ;;
            studio) src="${ROOT}/examples/studio/main.mojo"; default_name="flint-studio" ;;
            cycles) src="${ROOT}/examples/cycles/main.mojo"; default_name="flint-cycles" ;;
            kms)    src="${ROOT}/examples/kms_console/main.mojo"; default_name="flint-kms" ;;
            kms3d)  src="${ROOT}/examples/kms_3d/main.mojo"; default_name="flint-kms3d" ;;
            *)
                if [[ "$target" == /* ]]; then
                    src="$target"
                elif [[ -f "${CALLER_PWD}/${target}" ]]; then
                    src="${CALLER_PWD}/${target}"
                elif [[ -f "${ROOT}/${target}" ]]; then
                    src="${ROOT}/${target}"
                else
                    echo "[Flint Package] ERROR: Unknown target or missing .mojo file: $target" >&2
                    return 1
                fi
                default_name="$(basename "$src" .mojo)"
                ;;
        esac
        [[ -z "$proj_name" ]] && proj_name="$default_name"
        extra_inc=""
        build_bin="${ROOT}/build/${proj_name}"
    fi

    if [[ ! -f "$src" ]]; then
        echo "[Flint Package] ERROR: Entry source not found: ${src}" >&2
        return 1
    fi

    if [[ -z "$out_dir" ]]; then
        out_dir="${CALLER_PWD}/dist/${proj_name}"
    elif [[ "$out_dir" != /* ]]; then
        out_dir="${CALLER_PWD}/${out_dir}"
    fi
    mkdir -p "${out_dir}/bin" "${out_dir}/lib"
    out_dir="$(cd "$out_dir" && pwd)"

    if [[ -n "$symbols_dir" ]]; then
        [[ "$symbols_dir" == /* ]] || symbols_dir="$CALLER_PWD/$symbols_dir"
        symbols_dir="$(realpath -m -- "$symbols_dir")" || return 1
        if [[ "$symbols_dir" == "$out_dir" || "$symbols_dir" == "$out_dir/"* ]]; then
            echo "[Flint Package] Choose a private symbol directory outside the player bundle." >&2
            return 1
        fi
        command -v objcopy >/dev/null || { echo "[Flint Package] --symbols requires objcopy." >&2; return 1; }
        mkdir -p -- "$symbols_dir" || return 1
        line_tables=1
    fi

    if ! command -v chrpath >/dev/null 2>&1; then
        echo "[Flint Package] ERROR: 'chrpath' is required to rewrite ELF RUNPATH to '\$ORIGIN/../lib'." >&2
        return 1
    fi

    # Finish every ELF mutation before signing. A packaged player must
    # authenticate its plugin even when detached from the original project.
    local gameplay_bundled=0 gp_entry_rel="" player_pin="" player_pkg="${FLINT_USE_MOJOPKG:-1}"
    if [[ "$mode" == "project" ]]; then
        gp_entry_rel="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" "project" "gameplay_entry" || true)"
    fi
    if [[ -n "$gp_entry_rel" ]]; then
        local gp_stamp_dirty="${FLINT_STAMP_DIRTY:-0}" gp="$out_dir/lib/gameplay.so"
        local signer="$ROOT/build/flint-sign-gameplay" signing
        [[ "${FLINT_GATE_ACTIVE:-0}" == "1" ]] || gp_stamp_dirty="1"
        # Never sign a previously staged (and potentially modified) library.
        rm -f -- "$gp.sig" || return 1
        FLINT_FORCE_BUILD=1 FLINT_STAMP_DIRTY="$gp_stamp_dirty" FLINT_PACKAGE_LINE_TABLES="$line_tables" \
            cmd_gameplay_so --release --out "$gp" || return 1
        chrpath -r '$ORIGIN' "$gp" >/dev/null || return 1
        chmod 0644 "$gp" || return 1
        if [[ "$line_tables" == 1 ]]; then
            archive_package_symbols "$gp" "$symbols_dir" shared || return 1
        elif [[ "$strip_release" == 1 ]]; then
            if command -v objcopy >/dev/null 2>&1; then
                objcopy --strip-unneeded "$gp" || return 1
            elif command -v strip >/dev/null 2>&1; then
                strip --strip-unneeded "$gp" || return 1
            fi
        fi
        FLINT_USE_MOJOPKG=0 compile_mojo tools/sign_gameplay.mojo "$signer" -O3 || return 1
        signing="$("$signer" "$gp" "$CALLER_PWD")" || return 1
        if [[ ! "$signing" =~ ^(bundle|external)[[:space:]]([0-9a-f]{64})$ ]]; then
            echo "[Flint Package] ERROR: Invalid gameplay signing result." >&2
            return 1
        fi
        player_pin="${BASH_REMATCH[2]}"
        if [[ "${BASH_REMATCH[1]}" == external ]]; then
            echo "[Flint Package] Publisher key pinned. Sign the final gameplay library and supply $gp.sig before distribution." >&2
        fi
        # The package layer may have already evaluated get_defined_string.
        player_pkg=0
        gameplay_bundled=1
    fi

    echo "[Flint Package] Building ${proj_name} (${src}) ..."
    mkdir -p "$(dirname "$build_bin")"
    FLINT_WERROR="$eff_werror" FLINT_DETERMINISTIC_FP="$eff_det_fp" FLINT_STRIP_SOURCE_PATHS="$((1 - line_tables))" FLINT_PACKAGE_LINE_TABLES="$line_tables" FLINT_GC_SECTIONS=1 \
        _flint_player_pin="$player_pin" FLINT_USE_MOJOPKG="$player_pkg" compile_mojo "$src" "$build_bin" "$opt" "$extra_inc" || return 1

    cp -f "$build_bin" "${out_dir}/bin/${proj_name}"
    chmod 0755 "${out_dir}/bin/${proj_name}"
    chrpath -r '$ORIGIN/../lib' "${out_dir}/bin/${proj_name}" >/dev/null
    if command -v readelf >/dev/null 2>&1; then
        local rpath_check
        rpath_check="$(readelf -d "${out_dir}/bin/${proj_name}" 2>/dev/null | grep -E 'RUNPATH|RPATH' || true)"
        if grep -Fq "$ROOT" <<<"$rpath_check" || grep -Fq "/.pixi/" <<<"$rpath_check"; then
            echo "[Flint Package] ERROR: Packaged binary RUNPATH still references repo/pixi: ${rpath_check}" >&2
            return 1
        fi
    fi

    local mojo_lib_dir=""
    if [[ -n "${MOJO_PREFIX:-}" && -d "${MOJO_PREFIX}/lib" ]]; then
        mojo_lib_dir="${MOJO_PREFIX}/lib"
    else
        local cand_dir
        cand_dir="$(cd "$(dirname "$MOJO_BIN")/.." && pwd)/lib"
        [[ -d "$cand_dir" ]] && mojo_lib_dir="$cand_dir"
    fi

    local so_name
    # Mojo 1.3 links LLVM support through KGEN and both driver libraries through
    # the async bindings. Keep these in the runtime allowlist, even for games
    # that load the async bindings only after startup.
    local runtime_libs=(
        libKGENCompilerRTShared.so libMSupportGlobals.so libLLVMSupport.so
        libAsyncRTRuntimeGlobals.so libAsyncRTMojoBindings.so
        libMDriver.so libMDriverCompilation.so
    )
    for so_name in "${runtime_libs[@]}"; do
        local so_src=""
        if [[ -n "$mojo_lib_dir" && -f "${mojo_lib_dir}/${so_name}" ]]; then
            so_src="${mojo_lib_dir}/${so_name}"
        elif command -v ldd >/dev/null 2>&1; then
            so_src="$(ldd "${out_dir}/bin/${proj_name}" 2>/dev/null | awk -v n="$so_name" '$1 == n && $3 ~ /^\// {print $3; exit}' || true)"
        fi
        if [[ -n "$so_src" && -f "$so_src" ]]; then
            cp -L -f "$so_src" "${out_dir}/lib/${so_name}"
            chmod 0644 "${out_dir}/lib/${so_name}"
        fi
    done

    if [[ "$line_tables" == 1 ]]; then
        archive_package_symbols "$out_dir/bin/$proj_name" "$symbols_dir" exec || return 1
    elif [[ "$strip_release" == 1 ]]; then
        if command -v objcopy >/dev/null 2>&1; then
            objcopy --strip-all "$out_dir/bin/$proj_name" || return 1
        elif command -v strip >/dev/null 2>&1; then
            strip --strip-all "$out_dir/bin/$proj_name" || return 1
        fi
    fi
    report_elf_size_budget "$out_dir/bin/$proj_name" "$max_binary_mb" "$strict_budget" || return 1
    if [[ "$gameplay_bundled" == 1 && -f "$out_dir/lib/gameplay.so" ]]; then
        report_elf_size_budget "$out_dir/lib/gameplay.so" "$max_binary_mb" "$strict_budget" || return 1
    fi

    local has_flpk=0
    local packed_flpk="${out_dir}/${pack_output_name}"
    if [[ -n "$assets_dir" && -d "$assets_dir" ]]; then
        local abs_assets cook_cache_dir
        abs_assets="$(cd "$assets_dir" && pwd)"
        if [[ "$mode" == "project" ]]; then
            cook_cache_dir="${CALLER_PWD}/build/cook_cache"
        else
            cook_cache_dir="${ROOT}/build/cook_cache/${proj_name}"
        fi

        local cookable_files=()
        local extra_loose_files=()
        local all_files=()
        local f
        while IFS= read -r -d '' f; do
            all_files+=("$f")
            case "$f" in
                *.flmeta)
                    ;;
                *.glb|*.png|*.jpg|*.jpeg|*.hdr|*.exr|*.ttf|*.wav|*.qoa|*.flscn|*.flscnb|*.flprefab|*.flmat|*.flanim|*.flrig|*.json)
                    cookable_files+=("$f")
                    ;;
                *)
                    extra_loose_files+=("$f")
                    ;;
            esac
        done < <(find "$abs_assets" -type f -print0 | sort -z)

        if [[ ${#cookable_files[@]} -gt 0 ]]; then
            echo "[Flint Package] Cooking ${#cookable_files[@]} asset file(s) -> ${packed_flpk} (cache=${cook_cache_dir}) ..."
            compile_mojo "${ROOT}/examples/pack_cli/main.mojo" "${ROOT}/build/flint-pack" "-O3" "" >&2
            "${ROOT}/build/flint-pack" --cook "$abs_assets" "$packed_flpk" --cache-dir "$cook_cache_dir"
            if [[ ! -s "$packed_flpk" ]]; then
                echo "[Flint Package] ERROR: Failed to cook assets into ${packed_flpk}" >&2
                return 1
            fi
            chmod 0644 "$packed_flpk"
            has_flpk=1
        else
            rm -f "$packed_flpk"
        fi

        if [[ "$loose_assets" -eq 1 || ${#extra_loose_files[@]} -gt 0 ]]; then
            local copy_list=()
            if [[ "$loose_assets" -eq 1 ]]; then
                copy_list=("${all_files[@]}")
            else
                copy_list=("${extra_loose_files[@]}")
            fi
            local src_f
            for src_f in "${copy_list[@]}"; do
                [[ -n "$src_f" ]] || continue
                local dest_rel="assets/${src_f#${abs_assets}/}"
                mkdir -p "${out_dir}/$(dirname "$dest_rel")"
                cp -f "$src_f" "${out_dir}/${dest_rel}"
                chmod 0644 "${out_dir}/${dest_rel}"
            done
        fi
    fi

    if [[ "$mode" == "project" && -f "${CALLER_PWD}/flint.toml" ]]; then
        if [[ "$has_flpk" -eq 1 || "$gameplay_bundled" -eq 1 ]]; then
            awk -v po="$pack_output_name" -v pack="$has_flpk" -v gameplay="$gameplay_bundled" '
                function strip_toml_comment(s,    i, n, ch, q, esc, sq) {
                    sq = sprintf("%c", 39)
                    n = length(s)
                    q = ""
                    esc = 0
                    for (i = 1; i <= n; i++) {
                        ch = substr(s, i, 1)
                        if (q == "") {
                            if (ch == "#") return substr(s, 1, i - 1)
                            if (ch == "\"" || ch == sq) { q = ch; esc = 0 }
                        } else if (q == "\"") {
                            if (esc) esc = 0
                            else if (ch == "\\") esc = 1
                            else if (ch == "\"") q = ""
                        } else if (ch == sq) {
                            q = ""
                        }
                    }
                    return s
                }
                BEGIN { in_assets = 0; in_project = 0 }
                /^[[:space:]]*\[/ {
                    hdr = strip_toml_comment($0); gsub(/\r$/, "", hdr); gsub(/^[[:space:]]+|[[:space:]]+$/, "", hdr)
                    in_assets = (hdr == "[assets]")
                    in_project = (hdr == "[project]")
                    if (in_project && gameplay) {
                        print
                        print "gameplay_output = \"lib/gameplay.so\""
                        next
                    }
                }
                in_project && gameplay && /^[[:space:]]*gameplay_output[[:space:]]*=/ { next }
                pack && ((in_assets && /^[[:space:]]*(pack_output|pak_path)[[:space:]]*=/) || (in_project && /^[[:space:]]*pak_path[[:space:]]*=/)) {
                    match($0, /^[[:space:]]*/)
                    indent = substr($0, 1, RLENGTH)
                    eq = index($0, "=")
                    k = substr($0, RLENGTH + 1, eq - RLENGTH - 1)
                    gsub(/[[:space:]]+$/, "", k)
                    rhs = substr($0, eq + 1)
                    gsub(/^[[:space:]]+/, "", rhs)
                    q = (substr(rhs, 1, 1) == sprintf("%c", 39)) ? sprintf("%c", 39) : "\""
                    print indent k " = " q po q
                    next
                }
                { print }
            ' "${CALLER_PWD}/flint.toml" > "${out_dir}/flint.toml"
        else
            cp -f "${CALLER_PWD}/flint.toml" "${out_dir}/flint.toml"
        fi
    else
        cat > "${out_dir}/flint.toml" <<EOF
[project]
name = "${proj_name}"
version = "${proj_version}"
target = "${target}"

[engine]
flint_version = ">=5.0"
deterministic_fp = true
werror = true

[assets]
pack_output = "$([[ "$has_flpk" -eq 1 ]] && echo "$pack_output_name" || echo "")"
EOF
    fi
    chmod 0644 "${out_dir}/flint.toml"

    local pack_export=""
    if [[ "$has_flpk" -eq 1 ]]; then
        printf -v pack_export 'export FLINT_ASSET_PACK=%q' "$pack_output_name"
    fi
    cat > "${out_dir}/run.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
HERE="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="\${HERE}/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
cd "\$HERE"
${pack_export}
exec "\${HERE}/bin/${proj_name}" "\$@"
EOF
    chmod 0755 "${out_dir}/run.sh"
    if [[ "$platform" == windows ]]; then
        local win_exe="${out_dir}/bin/${proj_name}.exe"
        if [[ -f "${out_dir}/bin/${proj_name}" && ! -f "$win_exe" ]]; then
            mv -f "${out_dir}/bin/${proj_name}" "$win_exe"
        fi
        cat > "${out_dir}/run.bat" <<EOF
@echo off
setlocal
"%~dp0bin\\${proj_name}.exe" %*
EOF
        echo "[Flint Package] Packaged native Windows bundle (${win_exe}, run.bat)."
    elif [[ "$platform" == macos ]]; then
        local app_bundle="${out_dir}/${proj_name}.app"
        mkdir -p "${app_bundle}/Contents/MacOS" "${app_bundle}/Contents/Frameworks" "${app_bundle}/Contents/Resources"
        if [[ -f "${out_dir}/bin/${proj_name}" ]]; then
            cp -f "${out_dir}/bin/${proj_name}" "${app_bundle}/Contents/MacOS/${proj_name}"
            chmod 0755 "${app_bundle}/Contents/MacOS/${proj_name}"
        fi
        if [[ -d "${out_dir}/lib" ]]; then
            cp -a "${out_dir}/lib/." "${app_bundle}/Contents/Frameworks/" 2>/dev/null || true
        fi
        if [[ -f "${out_dir}/${pack_output_name}" ]]; then
            cp -f "${out_dir}/${pack_output_name}" "${app_bundle}/Contents/Resources/${pack_output_name}"
        fi
        cat > "${app_bundle}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>${proj_name}</string>
  <key>CFBundleIdentifier</key><string>com.flint.${proj_name}</string>
  <key>CFBundleVersion</key><string>${proj_version}</string>
  <key>CFBundleExecutable</key><string>${proj_name}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
        echo "[Flint Package] Packaged native macOS .app bundle (${app_bundle})."
    elif [[ "$platform" == windows-wsl2 ]]; then
        # Rebuild on a differently architected Windows PC using the same sources and lockfile.
        local kit
        kit="$(mktemp -d -- "$out_dir/.wsl-source.XXXXXX")"
        mkdir -p "$kit/engine" "$kit/game"
        cp -a "$ROOT/src" "$kit/engine/"
        cp "$ROOT/pixi.toml" "$ROOT/pixi.lock" "$kit/engine/"
        cp -a "$ROOT/licenses" "$kit/engine/"
        cp -a "$CALLER_PWD/src" "$kit/game/"
        if [[ -d "$CALLER_PWD/.flint/packages" ]]; then
            mkdir -p "$kit/game/.flint"
            cp -a "$CALLER_PWD/.flint/packages" "$kit/game/.flint/"
        fi
        if [[ -f "$CALLER_PWD/flint-lock.toml" ]]; then
            cp -f "$CALLER_PWD/flint-lock.toml" "$kit/game/flint-lock.toml"
        fi
        local entry="${src#"$CALLER_PWD/"}"
        [[ "$entry" != "$src" && "$entry" != *".."* ]] || { echo "WSL source kit requires a project-local entry" >&2; return 1; }
        if [[ "$entry" != src/* ]]; then
            mkdir -p "$kit/game/$(dirname "$entry")"
            cp "$src" "$kit/game/$entry"
        fi
        printf '%s\n' "$entry" > "$kit/entry"
        printf '%s\n' "$opt" > "$kit/optimization"
        : > "$kit/flags"
        if [[ "$eff_werror" != 0 ]]; then echo --Werror >> "$kit/flags"; fi
        if [[ "$eff_det_fp" != 0 ]]; then printf '%s\n' --fp-mode contract=off >> "$kit/flags"; fi
        if [[ "$gameplay_bundled" -eq 1 ]]; then
            local gp_src
            gp_src="$gp_entry_rel"
            [[ "$gp_src" == /* ]] || gp_src="$CALLER_PWD/$gp_src"
            gp_src="$(realpath -- "$gp_src")"
            [[ "$gp_src" == "$CALLER_PWD/"* ]] || { echo "WSL source kit requires a project-local gameplay entry" >&2; return 1; }
            local gp_relative="${gp_src#"$CALLER_PWD/"}"
            if [[ "$gp_relative" != src/* ]]; then
                mkdir -p -- "$kit/game/$(dirname "$gp_relative")"
                cp -- "$gp_src" "$kit/game/$gp_relative"
            fi
            printf '%s\n' "$gp_relative" > "$kit/gameplay-entry"
        fi
        uname -m > "$kit/build-arch"
        if [[ -d "$out_dir/wsl-source" && -f "$out_dir/wsl-source/entry" ]]; then
            local old_kit
            old_kit="$(mktemp -d -- "$out_dir/.wsl-previous.XXXXXX")"
            mv -T "$out_dir/wsl-source" "$old_kit"
            if ! mv -T "$kit" "$out_dir/wsl-source"; then
                mv -T "$old_kit" "$out_dir/wsl-source"
                return 1
            fi
            rm -rf -- "$old_kit"
        else
            mv -T "$kit" "$out_dir/wsl-source"
        fi
        echo "[Flint Package] Bundled project and Flint source for first-run WSL builds."
        cat > "$out_dir/run-wsl.sh" <<'WSL_RUN'
#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
kit="$here/wsl-source"
if [[ "$(uname -m)" == "$(cat "$kit/build-arch")" && "${FLINT_WSL_REBUILD:-0}" != 1 ]]; then
    exec bash "$here/run.sh" "$@"
fi
# Pixi installs the locked runtime for the receiving machine's Linux architecture.
pixi_bin="$(command -v pixi || true)"
[[ -n "$pixi_bin" ]] || pixi_bin="$HOME/.pixi/bin/pixi"
[[ -x "$pixi_bin" ]] || { echo "Install Pixi in the WSL distribution to build for $(uname -m)." >&2; exit 1; }
cache="${XDG_CACHE_HOME:-$HOME/.cache}/flint-wsl"
mkdir -p "$cache"
# Contents, not filenames or timestamps, identify a revision of this kit.
key="$(cd "$kit" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
build="$cache/$key"
mkdir -p "$build"
exec 9>"$build/build.lock"
flock 9
pkg_incs=()
if [[ -d "$kit/game/.flint/packages" ]]; then
    pkg_incs+=(-I "$kit/game/.flint/packages")
    for kit_src in "$kit/game/.flint/packages"/*/src; do
        [[ -d "$kit_src" ]] && pkg_incs+=(-I "$kit_src")
    done
fi
if [[ ! -x "$build/player" ]]; then
    cp "$kit/engine/pixi.toml" "$kit/engine/pixi.lock" "$build/"
    "$pixi_bin" install --locked --manifest-path "$build/pixi.toml"
    mapfile -t flags < "$kit/flags"
    "$pixi_bin" run --manifest-path "$build/pixi.toml" mojo build "$kit/game/$(cat "$kit/entry")" \
        -I "$kit/game/src" -I "$kit/engine/src" "${pkg_incs[@]}" "$(cat "$kit/optimization")" "${flags[@]}" -o "$build/player.next"
    mv "$build/player.next" "$build/player"
fi
if [[ -f "$kit/gameplay-entry" ]]; then
    if [[ ! -f "$build/gameplay.so" ]]; then
        mapfile -t flags < "$kit/flags"
        "$pixi_bin" run --manifest-path "$build/pixi.toml" mojo build "$kit/game/$(cat "$kit/gameplay-entry")" \
            -I "$kit/game/src" -I "$kit/engine/src" "${pkg_incs[@]}" --emit shared-lib -O3 "${flags[@]}" -o "$build/gameplay.next.so"
        mv "$build/gameplay.next.so" "$build/gameplay.so"
    fi
    export FLINT_GAMEPLAY_PLUGIN="$build/gameplay.so"
fi
flock -u 9
cd "$here"
export LD_LIBRARY_PATH="$build/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$build/player" "$@"
WSL_RUN
        chmod 0755 "$out_dir/run-wsl.sh"
        cp "$ROOT/tools/Play-WSL.cmd" "$out_dir/Play-WSL.cmd"
        cat > "$out_dir/Windows-README.txt" <<'WSL_README'
Extract the entire folder, then open Play-WSL.cmd.
This build runs on Windows through a configured WSL2 Linux distribution.
Graphical play requires WSLg and a working Vulkan driver inside that distribution.
The bundled binary runs directly on the matching CPU architecture (see MANIFEST.txt).
For a different architecture, install Pixi inside WSL and launch again. The first
run downloads the locked Linux toolchain, compiles the included project and engine
sources, and caches the player for subsequent launches.
WSL_README
    fi


    local git_commit="dev"
    if git rev-parse --short HEAD >/dev/null 2>&1; then
        git_commit="$(git rev-parse --short HEAD)"
    fi
    local mojo_ver
    mojo_ver="$("$MOJO_BIN" --version 2>/dev/null | awk '{print $2}' || echo "1.3.0")"
    local bin_sha="unknown"
    local sha_target="${out_dir}/bin/${proj_name}"
    [[ -f "${out_dir}/bin/${proj_name}.exe" ]] && sha_target="${out_dir}/bin/${proj_name}.exe"
    if command -v sha256sum >/dev/null 2>&1 && [[ -f "$sha_target" ]]; then
        bin_sha="$(sha256sum "$sha_target" | awk '{print $1}')"
    fi
    local engine_revision game_revision="none" pack_sha="none" engine_lock_sha="unavailable"
    local engine_dirty="unknown" game_dirty="unknown"
    engine_revision="$(git -C "$ROOT" rev-parse --verify HEAD 2>/dev/null || echo unavailable)"
    if [[ "$engine_revision" != unavailable ]]; then
        engine_dirty=false
        [[ -z "$(git -C "$ROOT" status --porcelain -- .)" ]] || engine_dirty=true
    fi
    if [[ "$mode" == "project" ]]; then
        game_revision="$(git -C "$CALLER_PWD" rev-parse --verify HEAD 2>/dev/null || echo unversioned)"
        if [[ "$game_revision" != unversioned ]]; then
            game_dirty=false
            [[ -z "$(git -C "$CALLER_PWD" status --porcelain -- .)" ]] || game_dirty=true
        fi
    fi
    if [[ "$has_flpk" -eq 1 ]]; then
        pack_sha="$(sha256sum -- "$packed_flpk" | cut -d' ' -f1)"
    fi
    if [[ -f "$ROOT/pixi.lock" ]]; then
        install -m 0644 -- "$ROOT/pixi.lock" "$out_dir/engine-pixi.lock"
        engine_lock_sha="$(sha256sum -- "$out_dir/engine-pixi.lock" | cut -d' ' -f1)"
    fi
    local gameplay_sha="none"
    if [[ "$gameplay_bundled" == 1 ]]; then
        gameplay_sha="$(sha256sum -- "$out_dir/lib/gameplay.so" | cut -d' ' -f1)"
    fi
    local manifest_src="$src"
    if [[ "$mode" == "project" && "$manifest_src" == "${CALLER_PWD}/"* ]]; then
        manifest_src="${manifest_src#${CALLER_PWD}/}"
    elif [[ "$manifest_src" == "${ROOT}/"* ]]; then
        manifest_src="${manifest_src#${ROOT}/}"
    fi
    cat > "${out_dir}/MANIFEST.txt" <<EOF
name=${proj_name}
version=${proj_version}
mode=${mode}
source=${manifest_src}
binary=bin/${proj_name}
binary_sha256=${bin_sha}
gameplay_sha256=${gameplay_sha}
assets_pack_sha256=${pack_sha}
engine_revision=${engine_revision}
engine_dirty=${engine_dirty}
game_revision=${game_revision}
game_dirty=${game_dirty}
engine_lock_sha256=${engine_lock_sha}
mojo_version=${mojo_ver}
git_commit=${git_commit}
assets_pack=$([[ "$has_flpk" -eq 1 ]] && echo "$pack_output_name" || echo "none")
platform=$platform
build_profile=$profile
optimization=$opt
architecture=$(uname -m)
packaged_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF
    chmod 0644 "${out_dir}/MANIFEST.txt"

    echo "[Flint Package] Release bundle ready at: ${out_dir}"
}

cmd_new() (
    local first="${1:-}"
    if [[ -z "$first" ]]; then
        echo "Usage: tools/flint.sh new <target_directory> [--template <name>] [--force]" >&2
        exit 1
    fi
    if [[ "$first" == "-h" || "$first" == "--help" ]]; then
        python3 "${ROOT}/tools/flint_cli.py" new --help
        return $?
    fi
    local dest="$first"
    shift
    if [[ "$dest" != /* ]]; then
        dest="${CALLER_PWD}/${dest}"
    fi
    if [[ -e "$dest" && ! -d "$dest" ]]; then
        echo "[Flint] Target path exists and is not a directory: $dest" >&2
        return 1
    fi
    local has_force=0
    local has_template=0
    local has_help=0
    local arg
    for arg in "$@"; do
        case "$arg" in
            --force) has_force=1 ;;
            --template|-t|--template=*) has_template=1 ;;
            -h|--help) has_help=1 ;;
        esac
    done
    if [[ "$has_help" -eq 1 ]]; then
        python3 "${ROOT}/tools/flint_cli.py" new --help
        return $?
    fi
    mkdir -p -- "$dest"
    local scaffold_lock scaffold_path
    exec {scaffold_lock}<"$dest"
    flock -x "$scaffold_lock"
    for scaffold_path in src assets tools; do
        if [[ -L "$dest/$scaffold_path" || ( -e "$dest/$scaffold_path" && ! -d "$dest/$scaffold_path" ) ]]; then
            echo "[Flint] Project directory is occupied: $dest/$scaffold_path" >&2
            return 1
        fi
    done
    if [[ "$has_force" -eq 0 ]]; then
        for scaffold_path in flint.toml pixi.toml .gitignore README.md src/main.mojo src/gameplay.mojo assets/main.flscn tools/run.sh; do
            if [[ -e "$dest/$scaffold_path" || -L "$dest/$scaffold_path" ]]; then
                echo "[Flint] Existing project file would be overwritten: $dest/$scaffold_path" >&2
                return 1
            fi
        done
    fi

    local cli_args=("${ROOT}/tools/flint_cli.py" "new" "$dest" "--pin-commit" "--preserve-raw-name")
    [[ "$has_template" -eq 0 ]] && cli_args+=("--template" "studio-game")
    cli_args+=("$@")
    python3 "${cli_args[@]}" || return 1
    if [[ -f "${dest}/flint-pkg.toml" ]]; then
        python3 "${ROOT}/tools/flint_pkg.py" finalize-kit "$dest" >/dev/null || return 1
    fi
    local abs_dest
    abs_dest="$(cd "$dest" && pwd)"
    echo "[Flint] Scaffolded new standalone Flint v5 project (with flint.toml) at: ${abs_dest}"
)

cmd_gameplay_so() {
    local opt="-O1"
    local out_override=""
    local link_engine="${FLINT_USE_ENGINE_SO:-1}"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --fast|--debug)
                opt="-O0"
                shift
                ;;
            --release)
                opt="-O3"
                shift
                ;;
            --link-engine)
                link_engine="1"
                shift
                ;;
            --no-link-engine)
                link_engine="0"
                shift
                ;;
            --out)
                if [[ $# -lt 2 || -z "${2:-}" ]]; then
                    echo "[Flint] ERROR: --out requires a file path." >&2
                    return 1
                fi
                out_override="$2"
                shift 2
                ;;
            --out=*)
                out_override="${1#--out=}"
                if [[ -z "$out_override" ]]; then
                    echo "[Flint] ERROR: --out requires a non-empty file path." >&2
                    return 1
                fi
                shift
                ;;
            *)
                echo "[Flint] ERROR: Unknown gameplay-so option: $1" >&2
                return 1
                ;;
        esac
    done

    local toml_file="${CALLER_PWD}/flint.toml"
    if [[ ! -f "$toml_file" ]]; then
        echo "[Flint] ERROR: No flint.toml found in ${CALLER_PWD}. Run from a Flint game project directory." >&2
        return 1
    fi
    validate_project_flint_version "$toml_file" || return 1

    local gp_entry gp_out
    gp_entry="$(read_flint_toml_value "$toml_file" "project" "gameplay_entry" || true)"
    gp_out="$(read_flint_toml_value "$toml_file" "project" "gameplay_output" || true)"
    [[ -z "$gp_entry" ]] && gp_entry="src/gameplay.mojo"
    [[ -z "$gp_out" ]] && gp_out="build/gameplay.so"
    if [[ -n "$out_override" ]]; then
        gp_out="$out_override"
    fi

    local src_path out_so
    if [[ "$gp_entry" == /* ]]; then
        src_path="$gp_entry"
    else
        src_path="${CALLER_PWD}/${gp_entry}"
    fi
    if [[ "$gp_out" == /* ]]; then
        out_so="$gp_out"
    else
        out_so="${CALLER_PWD}/${gp_out}"
    fi

    if [[ ! -f "$src_path" ]]; then
        echo "[Flint] ERROR: Gameplay plugin entry not found: ${src_path}" >&2
        return 1
    fi

    local toml_werror toml_det_fp eff_werror eff_det_fp
    toml_werror="$(read_flint_toml_value "$toml_file" "engine" "werror" || echo "true")"
    toml_det_fp="$(read_flint_toml_value "$toml_file" "engine" "deterministic_fp" || echo "true")"
    eff_werror="${FLINT_WERROR:-1}"
    eff_det_fp="${FLINT_DETERMINISTIC_FP:-1}"
    [[ "$toml_werror" == "false" ]] && eff_werror="0"
    [[ "$toml_det_fp" == "false" ]] && eff_det_fp="0"

    resolve_mojo
    write_build_stamp "$MOJO_BIN"

    local gp_extra_inc=""
    if [[ -d "${CALLER_PWD}/src" ]]; then
        gp_extra_inc="${CALLER_PWD}/src"
    fi

    local engine_so="${FLINT_ENGINE_SO:-}"
    if [[ -z "$engine_so" ]]; then
        if [[ -s "${CALLER_PWD}/build/libflint_engine.so" ]]; then
            engine_so="${CALLER_PWD}/build/libflint_engine.so"
        else
            engine_so="${ROOT}/build/libflint_engine.so"
        fi
    fi
    local shim_pre_inc=()
    if [[ "$link_engine" == "1" ]] || [[ "$link_engine" == "auto" && -s "$engine_so" ]]; then
        if [[ ! -s "$engine_so" ]]; then
            cmd_engine_so --fast --out "$engine_so" || return 1
        fi
        _flint_write_engine_so_shim "$engine_so"
        shim_pre_inc=(--pre-inc "${ROOT}/build/.flint_engine_shim" --link-so "$engine_so")
        export FLINT_ENGINE_SO="$engine_so"
        echo "[Flint] Linking gameplay plugin against libflint_engine.so + C-ABI shim -> ${engine_so#${ROOT}/}"
    fi

    echo "[Flint] Building gameplay plugin ${gp_entry} -> ${out_so} (${opt}) ..."
    if ! FLINT_WERROR="$eff_werror" FLINT_DETERMINISTIC_FP="$eff_det_fp" \
        compile_mojo --shared ${shim_pre_inc[@]+"${shim_pre_inc[@]}"} "$src_path" "$out_so" "$opt" "$gp_extra_inc"; then
        echo "[Flint] ERROR: Failed to build gameplay plugin shared library." >&2
        return 1
    fi

    echo "[Flint] Gameplay plugin built: ${out_so}"
}

_flint_write_engine_so_shim() {
    local so_path="${1:-${ROOT}/build/libflint_engine.so}"
    local shim_dir="${ROOT}/build/.flint_engine_shim"
    mkdir -p "$shim_dir"
    cat > "${shim_dir}/flint_engine_shim.mojo" <<EOF
"""Thin Pure-Mojo C-ABI runtime shim binding \`libflint_engine.so\`
(\`abi_version\`, \`build_stamp\`, \`world_new\`, \`world_free\`, \`quat_mul\`, \`log_info\`)."""
from std.collections import List
from flint.core.math import Quat
from flint.platform.dynlib import dl_close, dl_open, dl_sym
from flint.platform.os import env_value

comptime FLINT_DEFAULT_ENGINE_SO: String = "${so_path}"


struct FlintEngineShim(Movable):
    """Thin C-ABI \`dlopen\` handle for \`libflint_engine.so\` used by gameplay plugins & sketches."""
    var lib: Int
    var fn_abi_version: Int
    var fn_build_stamp: Int
    var fn_world_new: Int
    var fn_world_free: Int
    var fn_quat_mul: Int
    var fn_log_info: Int

    def __init__(out self):
        self.lib = 0
        self.fn_abi_version = 0
        self.fn_build_stamp = 0
        self.fn_world_new = 0
        self.fn_world_free = 0
        self.fn_quat_mul = 0
        self.fn_log_info = 0

    def __deinit__(deinit self):
        self.close()

    def open(mut self, path_override: String = "") -> Bool:
        self.close()
        var p = path_override
        if p.byte_length() == 0:
            p = env_value("FLINT_ENGINE_SO")
        if p.byte_length() == 0:
            p = FLINT_DEFAULT_ENGINE_SO
        self.lib = dl_open(p)
        if self.lib == 0:
            return False
        self.fn_abi_version = dl_sym(self.lib, "flint_engine_abi_version")
        self.fn_build_stamp = dl_sym(self.lib, "flint_engine_build_stamp")
        self.fn_world_new = dl_sym(self.lib, "flint_engine_ecs_world_new")
        self.fn_world_free = dl_sym(self.lib, "flint_engine_ecs_world_free")
        self.fn_quat_mul = dl_sym(self.lib, "flint_engine_math_quat_mul")
        self.fn_log_info = dl_sym(self.lib, "flint_engine_log_info")
        return self.fn_abi_version != 0 and self.fn_build_stamp != 0

    def has_full_abi(self) -> Bool:
        return (
            self.fn_abi_version != 0
            and self.fn_build_stamp != 0
            and self.fn_world_new != 0
            and self.fn_world_free != 0
            and self.fn_quat_mul != 0
            and self.fn_log_info != 0
        )

    def abi_version(self) -> Int:
        if self.fn_abi_version == 0:
            return 0
        var fp = self.fn_abi_version
        comptime AbiFn = def() thin abi("C") -> Int32
        return Int(Pointer(to=fp).unsafe_bitcast[AbiFn]()[unsafe_offset=0]())

    def build_stamp(self) -> String:
        if self.fn_build_stamp == 0:
            return String("")
        var fp = self.fn_build_stamp
        var buf = List[UInt8](length=256, fill=UInt8(0))
        comptime StampFn = def(Int, Int32) thin abi("C") -> Int32
        var n = Int(Pointer(to=fp).unsafe_bitcast[StampFn]()[unsafe_offset=0](Int(buf.unsafe_ptr()), Int32(256)))
        var copy_n = min(max(0, n), 255)
        var out = List[UInt8](capacity=copy_n)
        for i in range(copy_n):
            if buf[i] == UInt8(0):
                break
            out.append(buf[i])
        return String(unsafe_from_utf8=out)

    def world_new(self) -> Int:
        if self.fn_world_new == 0:
            return 0
        var fp = self.fn_world_new
        comptime WorldNewFn = def() thin abi("C") -> Int
        return Pointer(to=fp).unsafe_bitcast[WorldNewFn]()[unsafe_offset=0]()

    def world_free(self, world_handle: Int) -> Bool:
        if self.fn_world_free == 0 or world_handle == 0:
            return False
        var fp = self.fn_world_free
        comptime WorldFreeFn = def(Int) thin abi("C") -> Int32
        return Pointer(to=fp).unsafe_bitcast[WorldFreeFn]()[unsafe_offset=0](world_handle) != Int32(0)

    def quat_mul(self, a: Quat, b: Quat) -> Quat:
        if self.fn_quat_mul == 0:
            return a * b
        var abuf = List[Float32](capacity=4)
        abuf.append(a.x); abuf.append(a.y); abuf.append(a.z); abuf.append(a.w)
        var bbuf = List[Float32](capacity=4)
        bbuf.append(b.x); bbuf.append(b.y); bbuf.append(b.z); bbuf.append(b.w)
        var obuf = List[Float32](length=4, fill=Float32(0.0))
        var fp = self.fn_quat_mul
        comptime QuatMulFn = def(Int, Int, Int) thin abi("C") -> Int32
        var rc = Pointer(to=fp).unsafe_bitcast[QuatMulFn]()[unsafe_offset=0](
            Int(abuf.unsafe_ptr()), Int(bbuf.unsafe_ptr()), Int(obuf.unsafe_ptr())
        )
        _ = len(abuf)
        _ = len(bbuf)
        if rc == Int32(0):
            return a * b
        return Quat(obuf[0], obuf[1], obuf[2], obuf[3])

    def log_info(self, msg: String) -> Int:
        if self.fn_log_info == 0:
            return 0
        var owned = msg
        var sb = owned.as_bytes()
        var fp = self.fn_log_info
        comptime LogInfoFn = def(Int, Int32) thin abi("C") -> Int32
        var n = Int(Pointer(to=fp).unsafe_bitcast[LogInfoFn]()[unsafe_offset=0](
            Int(sb.unsafe_ptr()), Int32(len(sb))
        ))
        _ = owned.byte_length()
        return n

    def close(mut self):
        if self.lib != 0:
            _ = dl_close(self.lib)
            self.lib = 0
        self.fn_abi_version = 0
        self.fn_build_stamp = 0
        self.fn_world_new = 0
        self.fn_world_free = 0
        self.fn_quat_mul = 0
        self.fn_log_info = 0
EOF
}

_flint_verify_engine_so_dlopen() {
    local so_path="$1"
    python3 - "$so_path" <<'PY'
import ctypes, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file() or p.stat().st_size <= 0:
    sys.stderr.write(f"[Flint EngineSO] ERROR: missing/empty {p}\n")
    sys.exit(1)
lib = ctypes.CDLL(str(p))
lib.flint_engine_abi_version.restype = ctypes.c_int32
lib.flint_engine_build_stamp.argtypes = [ctypes.c_void_p, ctypes.c_int32]
lib.flint_engine_build_stamp.restype = ctypes.c_int32
abi = int(lib.flint_engine_abi_version())
buf = ctypes.create_string_buffer(256)
slen = int(lib.flint_engine_build_stamp(ctypes.cast(buf, ctypes.c_void_p), 256))
stamp = buf.value.decode("utf-8", errors="replace")
if abi < 11 or slen <= 0 or not stamp:
    sys.stderr.write(f"[Flint EngineSO] ERROR: invalid C-ABI response abi={abi} stamp={stamp!r}\n")
    sys.exit(1)
size_mib = p.stat().st_size / (1024.0 * 1024.0)
print(f"[Flint EngineSO] Verified dlopen {p.name}: abi={abi} stamp={stamp} size={size_mib:.2f} MiB")
PY
}

cmd_engine_so() {
    # Build shared engine core library (`build/libflint_engine.so`) + C-ABI header
    # (`build/flint_engine.h`) + thin Pure-Mojo shim (`build/.flint_engine_shim/flint_engine_shim.mojo`).
    local opt="-O3"
    local out_so="${ROOT}/build/libflint_engine.so"
    local verify_dlopen=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --fast|-O1) opt="-O1"; shift ;;
            --debug|-O0) opt="-O0"; shift ;;
            --release|-O3) opt="-O3"; shift ;;
            --verify) verify_dlopen=1; shift ;;
            --out|-o)
                out_so="${2:-}"
                shift 2
                ;;
            *)
                shift
                ;;
        esac
    done
    if [[ "$out_so" != /* ]]; then
        out_so="${CALLER_PWD}/${out_so}"
    fi
    resolve_mojo
    mkdir -p "${ROOT}/build" "$(dirname "$out_so")"
    local entry_mojo="${ROOT}/build/.flint_engine_so_entry.mojo"
    cat > "$entry_mojo" <<'EOF'
"""Flint shared engine core C-ABI library entry point (`libflint_engine.so`)."""

from std.ffi import external_call
from std.sys import size_of
from flint.core.build_info import build_stamp
from flint.core.log import LOG_CORE, log_info
from flint.core.math import Quat
from flint.ecs.world import World
from flint.platform.os import os_current_thread_id


@export("flint_engine_abi_version")
def flint_engine_abi_version() abi("C") -> Int32:
    """Returns the Flint Engine C-ABI version (`11`)."""
    return Int32(11)


@export("flint_engine_api_version")
def flint_engine_api_version() abi("C") -> Int32:
    """Backwards-compatible alias for `flint_engine_abi_version()`."""
    return Int32(11)


@export("flint_engine_build_stamp")
def flint_engine_build_stamp(out_buf: Int, out_cap: Int32) abi("C") -> Int32:
    """Copies the NUL-terminated engine build stamp into `out_buf` (up to `out_cap` bytes).
    Returns the full byte length of the stamp (excluding NUL)."""
    var stamp = build_stamp()
    var sb = stamp.as_bytes()
    var total = len(sb)
    if out_buf != 0 and out_cap > Int32(0):
        var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=out_buf)
        var max_copy = min(total, Int(out_cap) - 1)
        for i in range(max_copy):
            dst[unsafe_offset=i] = sb[i]
        dst[unsafe_offset=max_copy] = UInt8(0)
    _ = stamp.byte_length()
    return Int32(total)


@export("flint_engine_stamp_len")
def flint_engine_stamp_len() abi("C") -> Int32:
    """Returns the byte length of the engine build stamp."""
    _ = os_current_thread_id()
    return flint_engine_build_stamp(0, Int32(0))


@export("flint_engine_ecs_world_new")
def flint_engine_ecs_world_new() abi("C") -> Int:
    """Allocates and constructs a new `flint.core.ecs.World` on the heap. Free via `flint_engine_ecs_world_free`."""
    var raw = external_call["calloc", Int](Int(1), max(64, size_of[World]()))
    if raw == 0:
        return 0
    var ptr = Pointer[World, MutAnyOrigin](unsafe_from_address=raw)
    ptr.unsafe_write(World())
    return raw


@export("flint_engine_ecs_world_free")
def flint_engine_ecs_world_free(world_handle: Int) abi("C") -> Int32:
    """Destroys and frees a `World` previously returned by `flint_engine_ecs_world_new`."""
    if world_handle == 0:
        return Int32(0)
    var ptr = Pointer[World, MutAnyOrigin](unsafe_from_address=world_handle)
    var owned = ptr.unsafe_take_pointee()
    _ = owned^
    external_call["free", NoneType](world_handle)
    return Int32(1)


@export("flint_engine_math_quat_mul")
def flint_engine_math_quat_mul(a_ptr: Int, b_ptr: Int, out_ptr: Int) abi("C") -> Int32:
    """Multiplies two `[x, y, z, w]` `Float32` quaternions and writes `[x, y, z, w]` to `out_ptr`."""
    if a_ptr == 0 or b_ptr == 0 or out_ptr == 0:
        return Int32(0)
    var a = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=a_ptr)
    var b = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=b_ptr)
    var out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_ptr)
    var qa = Quat(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3])
    var qb = Quat(b[unsafe_offset=0], b[unsafe_offset=1], b[unsafe_offset=2], b[unsafe_offset=3])
    var q = qa * qb
    out[unsafe_offset=0] = q.x
    out[unsafe_offset=1] = q.y
    out[unsafe_offset=2] = q.z
    out[unsafe_offset=3] = q.w
    return Int32(1)


@export("flint_engine_log_info")
def flint_engine_log_info(msg_ptr: Int, msg_len: Int32) abi("C") -> Int32:
    """Logs a UTF-8 message slice of length `msg_len` (or NUL-terminated if `msg_len < 0`) via `flint.core.log`."""
    if msg_ptr == 0:
        return Int32(0)
    var src = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=msg_ptr)
    var n = Int(msg_len)
    if n < 0:
        n = 0
        while n < 4096 and src[unsafe_offset=n] != UInt8(0):
            n += 1
    else:
        n = min(n, 4096)
    var buf = List[UInt8](capacity=n)
    for i in range(n):
        buf.append(src[unsafe_offset=i])
    var text = String(unsafe_from_utf8=buf)
    log_info(LOG_CORE, text)
    return Int32(n)
EOF
    echo "[Flint] Building shared engine library -> ${out_so} (${opt}) ..."
    if ! compile_mojo --shared "$entry_mojo" "$out_so" "$opt" ""; then
        echo "[Flint] ERROR: Failed to build shared engine library ${out_so}." >&2
        return 1
    fi
    local out_hdr="$(dirname "$out_so")/flint_engine.h"
    cat > "$out_hdr" <<'HDR'
/* Flint Engine v11 Shared C-ABI Runtime Header (generated by `tools/flint.sh engine-so`). */
#ifndef FLINT_ENGINE_H
#define FLINT_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t flint_engine_abi_version(void);
int32_t flint_engine_api_version(void);
int32_t flint_engine_build_stamp(char *out_buf, int32_t out_cap);
int32_t flint_engine_stamp_len(void);
void *flint_engine_ecs_world_new(void);
int32_t flint_engine_ecs_world_free(void *world_handle);
int32_t flint_engine_math_quat_mul(const float *a_xyzw, const float *b_xyzw, float *out_xyzw);
int32_t flint_engine_log_info(const char *msg, int32_t msg_len);

#ifdef __cplusplus
}
#endif

#endif /* FLINT_ENGINE_H */
HDR
    _flint_write_engine_so_shim "$out_so"
    if [[ "$verify_dlopen" -eq 1 ]]; then
        _flint_verify_engine_so_dlopen "$out_so" || return 1
    fi
    echo "[Flint] Shared engine library built: ${out_so} (+ ${out_hdr} + flint_engine_shim.mojo)"
}

_flint_sketch_generate_wrapper() {
    local art_src="$1"
    local wrap_dst="$2"
    python3 -B - "$art_src" "$wrap_dst" "${ROOT}/tools" <<'PY'
import re
import sys

src_path, dst_path, tools_dir = sys.argv[1:]
sys.path.insert(0, tools_dir)
from sketch_sources import guest_source

with open(src_path, "r", encoding="utf-8") as f:
    body = guest_source(f.read())

is_raw_plugin = bool(re.search(r"^def\s+flint_plugin_api_version\s*\(", body, re.MULTILINE))
if not is_raw_plugin:
    def _sig_raises(text: str, fn_name: str) -> tuple[bool, bool]:
        m = re.search(rf"^def\s+{fn_name}\s*\(", text, re.MULTILINE)
        if not m:
            return (False, False)
        pos = m.end()
        depth = 1
        n = len(text)
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            pos += 1
        colon = text.find(":", pos)
        sig_tail = text[pos:colon] if colon != -1 else text[pos:pos + 80]
        return (True, bool(re.search(r"\braises\b", sig_tail)))

    has_main, main_raises = _sig_raises(body, "main")
    has_build, build_raises = _sig_raises(body, "sketch_build")
    if has_main:
        body = re.sub(r"^def\s+main\s*\(", "def _flint_user_sketch_main(", body, count=1, flags=re.MULTILINE)

    footer_lines = [
        "\n\nfrom flint.sketch.guest import (\n",
        "    Stage3D as _FlintGuestStage3D,\n",
        "    _GUEST_PLUGIN_API_VERSION,\n",
        "    _guest_bind_host,\n",
        "    _guest_step_host,\n",
        "    _guest_unload_host,\n",
        ")\n\n",
        '@export("flint_plugin_api_version")\n',
        'def flint_plugin_api_version() abi("C") -> UInt32:\n',
        "    return _GUEST_PLUGIN_API_VERSION\n\n",
        '@export("flint_plugin_on_load")\n',
        'def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:\n',
        "    if not _guest_bind_host(api_ptr, res_ptr, is_reload):\n",
        "        return Int32(-2)\n",
    ]
    if has_main:
        if main_raises:
            footer_lines += [
                "    try:\n",
                "        _flint_user_sketch_main()\n",
                "    except _err:\n",
                '        print("[Flint Sketch] ERROR:", _err)\n',
                "        return Int32(-1)\n",
            ]
        else:
            footer_lines += ["    _flint_user_sketch_main()\n"]
    elif has_build:
        footer_lines += ["    var _flint_s = _FlintGuestStage3D()\n"]
        if build_raises:
            footer_lines += [
                "    try:\n",
                "        sketch_build(_flint_s)\n",
                "    except _err:\n",
                '        print("[Flint Sketch] ERROR:", _err)\n',
                "        return Int32(-1)\n",
            ]
        else:
            footer_lines += ["    sketch_build(_flint_s)\n"]
        footer_lines += ["    _flint_s.run()\n"]
    else:
        footer_lines += [
            '    print("[Flint Sketch] ERROR: sketch must define def main() or def sketch_build(mut stage: Stage3D).")\n',
            "    return Int32(-1)\n",
        ]
    footer_lines += [
        "    return Int32(0)\n\n",
        '@export("flint_plugin_on_step")\n',
        'def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:\n',
        "    return _guest_step_host(api_ptr, res_ptr, dt)\n\n",
        '@export("flint_plugin_on_unload")\n',
        'def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:\n',
        "    _guest_unload_host()\n",
    ]
    body = body + "".join(footer_lines)

with open(dst_path, "w", encoding="utf-8") as f:
    f.write(body)
PY
}

_flint_sketch_file_sig() {
    python3 -B "${ROOT}/tools/sketch_sources.py" signature "$@"
}

_flint_sketch_emit_diag() {
    local diag_log="$1"
    local wrap_src="$2"
    local art_abs="$3"
    local staged_mod_dir="$4"
    local art_dir="$5"
    [[ -s "$diag_log" ]] || return 0
    python3 -B - "$diag_log" "$wrap_src" "$art_abs" "$staged_mod_dir" "$art_dir" <<'PY' >&2
import sys

log_path, wrap_src, art_abs, staged_mod_dir, art_dir = sys.argv[1:6]
with open(log_path, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()
text = text.replace(wrap_src, art_abs)
if staged_mod_dir:
    text = text.replace(staged_mod_dir, art_dir)
text = text.replace("_flint_user_sketch_main", "main")
sys.stderr.write(text)
PY
}

cmd_sketch() {
    local art_arg=""
    local opt="-O0"
    local fast_flag=0
    local shots_mode=0
    local frame_count="" fps="" web_preview=0 web_live=0 web_port="" web_runtime="" web_ui="" web_auto=0 web_hosted=0
    local -a web_module_args=()
    local wasm_backend_flag=""
    local web_audio_wasm="" web_world_wasm="" web_custom_wgsl="" web_custom_shader="" web_room="" web_relay=""
    local headless_smoke=0
    local headless_arg=0
    local out_arg=""
    local link_engine="${FLINT_USE_ENGINE_SO:-1}"

    if [[ "${1:-}" == "--new" ]]; then
        if [[ $# -ne 2 || -z "$2" ]]; then
            echo "Usage: bash tools/flint.sh sketch --new <file.mojo>" >&2
            return 1
        fi
        local dest="$2"
        [[ "$dest" == /* ]] || dest="${CALLER_PWD}/$dest"
        mkdir -p -- "$(dirname -- "$dest")"
        if ! (set -C; cat "${ROOT}/examples/sketches/learn/first_cube.mojo" >"$dest"); then
            echo "[Flint Sketch] Could not create $dest (the path must be new)." >&2
            return 1
        fi
        echo "[Flint Sketch] Created $dest"
        return 0
    fi

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help)
                echo "Flint Sketch Live Hot-Reload & Capture CLI"
                echo "  bash tools/flint.sh sketch <art.mojo> [options]"
                echo "  bash tools/flint.sh sketch --new <file.mojo>"
                echo ""
                echo "Options:"
                echo "  --shots              Render headless PNG screenshot and exit"
                echo "  --headless-smoke     Render smoke PNG screenshot and exit"
                echo "  --frames N           Render N headless PNGs from time 0, named frame-000000.png onward"
                echo "  --fps N              Integer frame rate for --frames (default 24)"
                echo "  --web-live           Interact with the running native sketch in a local browser"
                echo "  --port N             Loopback port for --web-live (default: automatically assigned)"
                echo "  --direct-wasm32      Require the direct wasm32 SDK (normally preferred when installed)"
                echo "  --pinned-wasm32      Force the pinned Mojo/LLVM callback compiler"
                echo "  --web-runtime FILE   Run a Mojo frame callback in an offline interactive HTML file"
                echo "  --web                Export a sketch and its companion behavior and controls"
                echo "  --web-hosted         Stream full textures and dense terrain after the first view"
                echo "  --web-ui FILE        Include browser controls (default: adjacent <sketch>.web.html)"
                echo "  --audio-wasm FILE    Embed compiled wasm32 AudioWorklet .wasm module in web export"
                echo "  --wasm-assets        Publish content-addressed Wasm modules alongside the HTML"
                echo "  --pcg-wasm FILE      Include the PCG module and enable terrain workers"
                echo "  --simd-pcg-wasm FILE, --simd-world-wasm FILE   Hosted SIMD alternatives"
                echo "  --world-wasm FILE    Embed compiled wasm32 6-DOF WorldRuntime .wasm module in web export"
                echo "  --custom-wgsl FILE   Embed WGSL custom surface shader snippet in web export"
                echo "  --custom-shader FILE Embed GLSL ES 3.00 custom surface shader snippet in web export"
                echo "  --room CODE          Multiplayer room code for <flint-stage room=...> web export"
                echo "  --relay URL          WebSocket crossplay relay URL for web export"
                echo "  --web-preview        Bake geometry, maps, lights and motion into an HTML file (--out, --frames, --fps)"
                echo "  --out <path>         PNG path for stills, new or empty directory for --frames"
                echo "                       Sequence default: build/shots/flint_sketch_frames"
                echo "  --headless           Run persistent watch/hot-reload loop without a window"
                echo "  --fast               Compile guest .so at -O0 for fast reload (non-fatal warnings locally)"
                echo "  --release            Compile guest .so at -O3"
                echo "  --link-engine        Wire thin C-ABI shim against build/libflint_engine.so"
                echo "  --no-link-engine     Disable build/libflint_engine.so shim wiring"
                echo "  -h, --help           Show this help message"
                return 0
                ;;
            --shots)
                shots_mode=1
                shift
                ;;
            --web-runtime|--web-runtime=*)
                if [[ "$1" == --web-runtime ]]; then
                    web_runtime="${2:-}"
                    shift
                    [[ $# -eq 0 ]] || shift
                else
                    web_runtime="${1#*=}"
                    shift
                fi
                if [[ -z "$web_runtime" ]]; then
                    echo "[Flint Sketch] ERROR: --web-runtime requires a Mojo callback file." >&2
                    return 1
                fi
                ;;
            --direct-wasm32|--pinned-wasm32)
                if [[ -n "$wasm_backend_flag" && "$wasm_backend_flag" != "$1" ]]; then
                    echo "[Flint Sketch] Choose one callback compiler." >&2; return 1
                fi
                wasm_backend_flag="$1"; shift ;;
            --web-hosted) web_hosted=1; web_auto=1; shift ;;
            --web) web_auto=1; shift ;;
            --web-ui|--web-ui=*)
                if [[ "$1" == --web-ui ]]; then
                    web_ui="${2:-}"
                    shift
                    [[ $# -eq 0 ]] || shift
                else
                    web_ui="${1#*=}"
                    shift
                fi
                [[ "$web_ui" == /* || -z "$web_ui" ]] || web_ui="$CALLER_PWD/$web_ui"
                if [[ ! -f "$web_ui" ]]; then
                    echo "[Flint Sketch] ERROR: --web-ui requires an HTML fragment file." >&2
                    return 1
                fi
                ;;
            --audio-wasm|--audio-wasm=*)
                if [[ "$1" == --audio-wasm ]]; then
                    web_audio_wasm="${2:-}"; shift; [[ $# -eq 0 ]] || shift
                else
                    web_audio_wasm="${1#*=}"; shift
                fi
                [[ "$web_audio_wasm" == /* || -z "$web_audio_wasm" ]] || web_audio_wasm="$CALLER_PWD/$web_audio_wasm"
                if [[ ! -f "$web_audio_wasm" ]]; then
                    echo "[Flint Sketch] ERROR: --audio-wasm file not found: $web_audio_wasm" >&2
                    return 1
                fi
                ;;
            --wasm-assets) web_module_args+=(--wasm-assets); shift ;;
            --pcg-wasm|--pcg-wasm=*|--simd-pcg-wasm|--simd-pcg-wasm=*|--simd-world-wasm|--simd-world-wasm=*)
                local module_flag="${1%%=*}" module_path=""
                if [[ "$1" == *=* ]]; then module_path="${1#*=}"; shift
                else module_path="${2:-}"; shift; [[ $# -eq 0 ]] || shift; fi
                [[ "$module_path" == /* ]] || module_path="$CALLER_PWD/$module_path"
                [[ -f "$module_path" ]] || { echo "[Flint Sketch] $module_flag requires a Wasm file" >&2; return 1; }
                web_module_args+=("$module_flag" "$module_path")
                if [[ "$module_flag" == --pcg-wasm ]]; then web_module_args+=(--worker); fi
                ;;
            --world-wasm|--world-wasm=*)
                if [[ "$1" == --world-wasm ]]; then
                    web_world_wasm="${2:-}"; shift; [[ $# -eq 0 ]] || shift
                else
                    web_world_wasm="${1#*=}"; shift
                fi
                [[ "$web_world_wasm" == /* || -z "$web_world_wasm" ]] || web_world_wasm="$CALLER_PWD/$web_world_wasm"
                if [[ ! -f "$web_world_wasm" ]]; then
                    echo "[Flint Sketch] ERROR: --world-wasm file not found: $web_world_wasm" >&2
                    return 1
                fi
                ;;
            --custom-wgsl|--custom-wgsl=*)
                if [[ "$1" == --custom-wgsl ]]; then
                    web_custom_wgsl="${2:-}"; shift; [[ $# -eq 0 ]] || shift
                else
                    web_custom_wgsl="${1#*=}"; shift
                fi
                [[ "$web_custom_wgsl" == /* || -z "$web_custom_wgsl" ]] || web_custom_wgsl="$CALLER_PWD/$web_custom_wgsl"
                if [[ ! -f "$web_custom_wgsl" ]]; then
                    echo "[Flint Sketch] ERROR: --custom-wgsl file not found: $web_custom_wgsl" >&2
                    return 1
                fi
                ;;
            --custom-shader|--custom-shader=*)
                if [[ "$1" == --custom-shader ]]; then
                    web_custom_shader="${2:-}"; shift; [[ $# -eq 0 ]] || shift
                else
                    web_custom_shader="${1#*=}"; shift
                fi
                [[ "$web_custom_shader" == /* || -z "$web_custom_shader" ]] || web_custom_shader="$CALLER_PWD/$web_custom_shader"
                if [[ ! -f "$web_custom_shader" ]]; then
                    echo "[Flint Sketch] ERROR: --custom-shader file not found: $web_custom_shader" >&2
                    return 1
                fi
                ;;
            --room|--room=*)
                if [[ "$1" == --room ]]; then
                    web_room="${2:-}"; shift; [[ $# -eq 0 ]] || shift
                else
                    web_room="${1#*=}"; shift
                fi
                ;;
            --relay|--relay=*)
                if [[ "$1" == --relay ]]; then
                    web_relay="${2:-}"; shift; [[ $# -eq 0 ]] || shift
                else
                    web_relay="${1#*=}"; shift
                fi
                ;;
            --web-preview) web_preview=1; shift ;;
            --web-live) web_live=1; shift ;;
            --port|--port=*)
                if [[ "$1" == --port ]]; then
                    web_port="${2:-}"; shift
                    [[ $# -eq 0 ]] || shift
                else
                    web_port="${1#--port=}"; shift
                fi
                if [[ ! "$web_port" =~ ^[0-9]{1,5}$ ]] || (( 10#$web_port > 65535 )); then
                    echo "[Flint Sketch] ERROR: --port requires an integer from 0 to 65535." >&2
                    return 1
                fi
                ;;
            --frames|--fps|--frames=*|--fps=*)
                local name="${1%%=*}" value
                if [[ "$1" == *=* ]]; then
                    value="${1#*=}"
                    shift
                else
                    value="${2:-}"
                    shift
                    [[ $# -eq 0 ]] || shift
                fi
                if [[ ! "$value" =~ ^[0-9]+$ || ! "$value" =~ [1-9] ]]; then
                    echo "[Flint Sketch] ERROR: $name requires a positive integer." >&2
                    return 1
                fi
                if [[ "$name" == --frames ]]; then
                    frame_count="$value"
                else
                    fps="$value"
                fi
                ;;
            --headless-smoke)
                headless_smoke=1
                shift
                ;;
            --headless)
                headless_arg=1
                shift
                ;;
            --fast)
                opt="-O0"
                fast_flag=1
                shift
                ;;
            --release)
                opt="-O3"
                fast_flag=0
                shift
                ;;
            --link-engine)
                link_engine="1"
                shift
                ;;
            --no-link-engine)
                link_engine="0"
                shift
                ;;
            --out)
                if [[ $# -lt 2 || -z "${2:-}" ]]; then
                    echo "[Flint Sketch] ERROR: --out requires a file path." >&2
                    return 1
                fi
                out_arg="$2"
                shift 2
                ;;
            --out=*)
                out_arg="${1#--out=}"
                if [[ -z "$out_arg" ]]; then
                    echo "[Flint Sketch] ERROR: --out requires a non-empty file path." >&2
                    return 1
                fi
                shift
                ;;
            -*)
                echo "[Flint Sketch] ERROR: Unknown option: $1" >&2
                return 1
                ;;
            *)
                if [[ -z "$art_arg" ]]; then
                    art_arg="$1"
                else
                    echo "[Flint Sketch] ERROR: Unexpected argument: $1" >&2
                    return 1
                fi
                shift
                ;;
        esac
    done

    if [[ -z "$art_arg" ]]; then
        echo "[Flint Sketch] ERROR: Missing <art.mojo> path. Run 'bash tools/flint.sh sketch --help' for options." >&2
        return 1
    fi

    if (( web_auto )); then
        if (( web_preview || web_live || headless_smoke || shots_mode )); then
            echo "[Flint Sketch] ERROR: Choose one web or capture mode." >&2
            return 1
        fi
        if [[ -z "$web_runtime" ]]; then
            local companion="${art_arg%.mojo}.behavior.mojo"
            if [[ "$(basename "$art_arg")" == main.mojo ]]; then
                companion="$(dirname "$art_arg")/behavior.mojo"
            fi
            [[ "$companion" == /* ]] || companion="$CALLER_PWD/$companion"
            if [[ -f "$companion" ]]; then
                web_runtime="$companion"
            else
                web_preview=1
            fi
        fi
    fi
    local -a callback_compiler=()
    if [[ -n "$wasm_backend_flag" && -z "$web_runtime" ]]; then
        echo "[Flint Sketch] $wasm_backend_flag requires a web sketch with a callback." >&2
        return 1
    fi
    if [[ "$wasm_backend_flag" == --pinned-wasm32 ]]; then
        callback_compiler=(--pinned-wasm32)
    elif [[ "$wasm_backend_flag" == --direct-wasm32 || ( -n "$web_runtime" && "${FLINT_MOJO_WASM_TARGET:-}" == direct ) ]]; then
        local wasm_mojo
        wasm_mojo="$(PYTHONPATH="$ROOT/tools" python3 -c 'from sketch_wasm import direct_sdk_compiler; print(direct_sdk_compiler() or "")')"
        if [[ -z "$wasm_mojo" ]]; then
            echo "[Flint Sketch] Direct SDK unavailable. Install it or set FLINT_WASM32_MOJO." >&2
            return 1
        fi
        callback_compiler=(--direct-wasm32 "$wasm_mojo")
    fi
    if [[ -n "$web_runtime" ]]; then
        if (( web_preview || web_live || shots_mode || headless_smoke )) || [[ -n "$frame_count$fps" ]]; then
            echo "[Flint Sketch] ERROR: --web-runtime uses a single initial scene. Choose one export mode." >&2
            return 1
        fi
        [[ "$web_runtime" == /* ]] || web_runtime="$CALLER_PWD/$web_runtime"
        if [[ ! -f "$web_runtime" ]]; then
            echo "[Flint Sketch] ERROR: Callback file not found: $web_runtime" >&2
            return 1
        fi
        web_preview=1
        out_arg="${out_arg:-build/web/runtime.html}"
    fi
    if [[ -n "$web_ui" && "$web_preview" != 1 ]]; then
        echo "[Flint Sketch] ERROR: --web-ui requires --web-preview or --web-runtime." >&2
        return 1
    fi
    if [[ -n "$web_port" && "$web_live" -eq 0 ]]; then
        echo "[Flint Sketch] ERROR: --port requires --web-live." >&2
        return 1
    fi
    if (( web_live )) && [[ -n "$frame_count$fps$out_arg" || "$shots_mode$headless_smoke$web_preview" != 000 ]]; then
        echo "[Flint Sketch] ERROR: Choose --web-live or an offline capture." >&2
        return 1
    fi
    if (( web_preview )); then
        frame_count="${frame_count:-1}"
        out_arg="${out_arg:-build/web/preview.html}"
    fi
    if [[ -n "$fps" && -z "$frame_count" ]]; then
        echo "[Flint Sketch] ERROR: --fps requires --frames." >&2
        return 1
    fi
    if [[ -n "$frame_count" && ( "$shots_mode" -eq 1 || "$headless_smoke" -eq 1 ) ]]; then
        echo "[Flint Sketch] ERROR: Choose either a still or --frames." >&2
        return 1
    fi

    local art_abs=""
    if [[ "$art_arg" == /* ]]; then
        art_abs="$art_arg"
    else
        art_abs="${CALLER_PWD}/${art_arg}"
    fi
    if [[ ! -f "$art_abs" ]]; then
        echo "[Flint Sketch] ERROR: Sketch file not found: ${art_abs}" >&2
        return 1
    fi

    local out_abs=""
    if [[ -n "$out_arg" ]]; then
        if [[ "$out_arg" == /* ]]; then
            out_abs="$out_arg"
        else
            out_abs="${CALLER_PWD}/${out_arg}"
        fi
    fi

    resolve_mojo
    if [[ "$opt" == "-O3" ]]; then
        write_build_stamp "$MOJO_BIN" --check-dirty
    else
        write_build_stamp "$MOJO_BIN"
    fi
    compile_mojo "${ROOT}/examples/sketch_host/main.mojo" "${ROOT}/build/flint-sketch-host" "-O3" ""

    local host_bin="${ROOT}/build/flint-sketch-host"
    local art_dir stem
    art_dir="$(dirname "$art_abs")"
    stem="$(basename "$art_abs" .mojo)"
    # The sketch host runs in the caller's project and loads guests from its build directory.
    local guest_dir="${CALLER_PWD}/build/sketch"
    mkdir -p "$guest_dir"
    local so_path="${guest_dir}/${stem}_$$.so"
    local wrap_dir
    wrap_dir="$(mktemp -d "${TMPDIR:-/tmp}/flint-sketch-wrap.XXXXXX")"
    local wrap_src="${wrap_dir}/${stem}_guest.mojo"
    local wasm_args=()
    if [[ -n "$web_runtime" ]]; then
        if (( ${#callback_compiler[@]} < 2 )); then callback_compiler+=("$MOJO_BIN"); fi
        if ! python3 "$ROOT/tools/sketch_wasm.py" "${callback_compiler[@]}" "$web_runtime" "$wrap_dir/behavior.wasm"; then
            rm -rf "$wrap_dir"
            return 1
        fi
        wasm_args+=("$wrap_dir/behavior.wasm")
    fi
    if [[ -n "$web_ui" ]]; then
        wasm_args+=(--ui "$web_ui")
    fi
    if [[ -n "$web_audio_wasm" ]]; then
        wasm_args+=(--audio-wasm "$web_audio_wasm")
    fi
    if [[ -n "$web_world_wasm" ]]; then
        wasm_args+=(--world-wasm "$web_world_wasm")
    fi
    wasm_args+=("${web_module_args[@]}")
    if [[ -n "$web_custom_wgsl" ]]; then
        wasm_args+=(--custom-wgsl "$web_custom_wgsl")
    fi
    if [[ -n "$web_custom_shader" ]]; then
        wasm_args+=(--custom-shader "$web_custom_shader")
    fi
    if [[ -n "$web_room" ]]; then
        wasm_args+=(--room "$web_room")
    fi
    if [[ -n "$web_relay" ]]; then
        wasm_args+=(--relay "$web_relay")
    fi

    local fp_args=()
    if [[ "${FLINT_DETERMINISTIC_FP:-1}" != "0" ]]; then
        fp_args=("--fp-mode" "contract=off")
    fi
    local eff_werror="${FLINT_WERROR:-1}"
    if [[ "$fast_flag" -eq 1 && -z "${FLINT_WERROR+x}" && -z "${CI:-}" && "$shots_mode" -eq 0 && "$headless_smoke" -eq 0 && -z "$frame_count" && "$web_preview" -eq 0 && "$web_auto" -eq 0 ]]; then
        eff_werror="0"
    fi
    local werror_args=()
    if [[ "$eff_werror" != "0" ]]; then
        werror_args=("--Werror")
    fi
    local debug_args=()
    [[ "${FLINT_PACKAGE_LINE_TABLES:-0}" != 1 ]] || debug_args=(-g1)

    local sketch_engine_so="${FLINT_ENGINE_SO:-${ROOT}/build/libflint_engine.so}"
    local sketch_use_engine_so=0
    if [[ "$link_engine" == "1" ]] || [[ "$link_engine" == "auto" && -s "$sketch_engine_so" ]]; then
        if [[ ! -s "$sketch_engine_so" ]]; then
            cmd_engine_so --fast --out "$sketch_engine_so" || { rm -rf "$wrap_dir"; return 1; }
        fi
        _flint_write_engine_so_shim "$sketch_engine_so"
        export FLINT_ENGINE_SO="$sketch_engine_so"
        sketch_use_engine_so=1
    fi

    _compile_sketch_guest() {
        local next_so="${so_path}.next.so"
        local diag_log="${wrap_dir}/compile_diag.log"
        rm -f "$next_so" "$diag_log"
        if ! python3 -B "${ROOT}/tools/sketch_sources.py" stage "$art_abs" "$wrap_dir/modules" \
            || ! _flint_sketch_generate_wrapper "$art_abs" "$wrap_src"; then
            rm -f "$next_so"
            return 1
        fi
        if [[ "$sketch_use_engine_so" -eq 1 && -f "${ROOT}/build/.flint_engine_shim/flint_engine_shim.mojo" ]]; then
            cp "${ROOT}/build/.flint_engine_shim/flint_engine_shim.mojo" "${wrap_dir}/modules/flint_engine_shim.mojo"
        fi
        local sketch_link_args=()
        if [[ "$sketch_use_engine_so" -eq 1 && -s "$sketch_engine_so" ]]; then
            sketch_link_args+=(--link-so "$sketch_engine_so")
        fi
        if ! compile_mojo --shared --no-fresh --diag-log "$diag_log" --pre-inc "$wrap_dir/modules" "${sketch_link_args[@]}" \
            "$wrap_src" "$next_so" "$opt" "$art_dir"; then
            _flint_sketch_emit_diag "$diag_log" "$wrap_src" "$art_abs" "${wrap_dir}/modules" "$art_dir"
            rm -f "$next_so"
            return 1
        fi
        _flint_sketch_emit_diag "$diag_log" "$wrap_src" "$art_abs" "${wrap_dir}/modules" "$art_dir"
        mv -f "$next_so" "$so_path"
        return 0
    }

    local last_sig=""
    last_sig="$(_flint_sketch_file_sig "$art_abs")"
    echo "[Flint Sketch] Building ${art_abs} -> ${so_path#${ROOT}/} (${opt}) ..."
    if ! _compile_sketch_guest; then
        echo "[Flint Sketch] ERROR: Initial sketch compile failed." >&2
        rm -f "$so_path" "${so_path}.next.so"
        rm -rf "$wrap_dir"
        return 1
    fi

    if [[ "$shots_mode" -eq 1 || "$headless_smoke" -eq 1 || -n "$frame_count" ]]; then
        local host_args=("$so_path")
        [[ -n "$frame_count" ]] && host_args+=("--frames" "$frame_count")
        [[ -n "$fps" ]] && host_args+=("--fps" "$fps")
        [[ "$shots_mode" -eq 1 ]] && host_args+=("--shots")
        [[ "$headless_smoke" -eq 1 ]] && host_args+=("--headless-smoke")
        if (( web_preview )); then
            if [[ -n "$web_runtime" ]]; then
                host_args+=("--web-runtime-scene")
            else
                host_args+=("--web-scene")
            fi
            host_args+=("--out" "$wrap_dir/scene.bin")
        elif [[ -n "$out_abs" ]]; then
            host_args+=("--out" "$out_abs")
        fi
        [[ "$headless_arg" -eq 1 ]] && host_args+=("--headless")
        local rc=0
        local skin_clips=0
        if [[ -n "$web_runtime" ]] && LC_ALL=C grep -aq flint_crossfade_clip "$wrap_dir/behavior.wasm"; then
            skin_clips=1
        fi
        (cd "$CALLER_PWD" && FLINT_EXPORT_SKIN_CLIPS="$skin_clips" "$host_bin" "${host_args[@]}") || rc=$?
        if (( web_preview && rc == 0 )); then
            if (( web_hosted )); then wasm_args+=(--hosted); fi
            python3 "$ROOT/tools/sketch_web.py" "$wrap_dir/scene.bin" "$out_abs" "$art_abs" "${wasm_args[@]}" || rc=$?
        fi
        rm -f "$so_path" "${so_path}.next.so"
        rm -rf "$wrap_dir"
        return "$rc"
    fi

    local host_args=("$so_path" "--watch" "$so_path")
    [[ "$headless_arg" -eq 1 ]] && host_args+=("--headless")

    local host_pid=0
    local use_inotify=0
    local inotify_pid=0
    local inotify_fifo=""
    _sketch_cleanup() {
        if [[ "$inotify_pid" -gt 0 ]] && kill -0 "$inotify_pid" 2>/dev/null; then
            kill -TERM "$inotify_pid" 2>/dev/null || true
            wait "$inotify_pid" 2>/dev/null || true
        fi
        if [[ "$use_inotify" -eq 1 ]]; then
            exec 3<&- 2>/dev/null || true
        fi
        if [[ "$host_pid" -gt 0 ]] && kill -0 "$host_pid" 2>/dev/null; then
            kill -TERM "$host_pid" 2>/dev/null || true
            local _i
            for _i in 1 2 3 4 5 6 7 8 9 10; do
                kill -0 "$host_pid" 2>/dev/null || break
                sleep 0.05
            done
            kill -KILL "$host_pid" 2>/dev/null || true
            wait "$host_pid" 2>/dev/null || true
        fi
        rm -f "$so_path" "${so_path}.next.so"
        rm -rf "$wrap_dir"
    }
    trap 'trap - EXIT INT TERM; _sketch_cleanup; exit 0' INT TERM
    trap '_sketch_cleanup' EXIT

    if command -v inotifywait >/dev/null 2>&1; then
        inotify_fifo="${wrap_dir}/inotify.fifo"
        if mkfifo "$inotify_fifo" 2>/dev/null; then
            local inotify_opts=(-m -q -e close_write,moved_to,create,modify --format '%w%f')
            if [[ "$art_dir" != "/tmp" && "$art_dir" != "${TMPDIR:-/tmp}" && "$art_dir" != "${HOME:-}" && "$art_dir" != "/" ]]; then
                inotify_opts+=(-r)
            fi
            inotifywait "${inotify_opts[@]}" "$art_dir" >"$inotify_fifo" 2>/dev/null &
            inotify_pid=$!
            exec 3<>"$inotify_fifo"
            use_inotify=1
        fi
    fi

    local host_command=("$host_bin" "${host_args[@]}")
    if (( web_live )); then
        host_command=(python3 "$ROOT/tools/sketch_live.py" "$host_bin" "$so_path" --port "${web_port:-0}")
    elif (( headless_arg )) && command -v nice >/dev/null 2>&1; then
        # Software Vulkan can occupy every core while the next guest builds.
        # Let the compiler run ahead of the headless preview's worker threads.
        host_command=(env LP_NUM_THREADS="${LP_NUM_THREADS:-3}" nice -n 5 "${host_command[@]}")
    fi
    (cd "$CALLER_PWD" && exec "${host_command[@]}") &
    host_pid=$!

    while true; do
        if ! kill -0 "$host_pid" 2>/dev/null; then
            local hrc=0
            wait "$host_pid" || hrc=$?
            host_pid=0
            trap - EXIT INT TERM
            _sketch_cleanup
            return "$hrc"
        fi
        local cur_sig=""
        if [[ "$use_inotify" -eq 1 ]]; then
            if ! kill -0 "$inotify_pid" 2>/dev/null; then
                use_inotify=0
                inotify_pid=0
                exec 3<&- 2>/dev/null || true
                continue
            fi
            local _ev=""
            if ! IFS= read -r -t 0.25 _ev <&3; then
                continue
            fi
            while IFS= read -r -t 0.02 _ev <&3; do :; done
            cur_sig="$(_flint_sketch_file_sig "$art_abs")"
        else
            cur_sig="$(_flint_sketch_file_sig "$art_abs" "$last_sig")"
        fi
        [[ -n "$cur_sig" ]] || continue
        if [[ "$cur_sig" != "missing" && "$cur_sig" != "$last_sig" ]]; then
            last_sig="$cur_sig"
            if [[ "$cur_sig" == 0:* ]]; then
                sleep 0.02
                cur_sig="$(_flint_sketch_file_sig "$art_abs")"
                [[ "$cur_sig" != "missing" ]] && last_sig="$cur_sig"
            fi
            echo "[Flint Sketch] Change detected; hot-reloading (${opt}) ..."
            if _compile_sketch_guest; then
                echo "[Flint Sketch] Reloaded ${so_path#${ROOT}/}."
            else
                echo "[Flint Sketch] Compile failed; keeping previous live sketch." >&2
            fi
        fi
    done
}

cmd_clean() {
    local clean_all=0
    local clean_cache=0
    local prune_cache=0
    local prune_max_gb="${FLINT_MOJO_CACHE_MAX_GB:-16}"
    local clean_tmp=0
    local dry_run=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --all|-a) clean_all=1; shift ;;
            --cache|-c) clean_cache=1; shift ;;
            --prune-cache)
                prune_cache=1
                shift
                if [[ $# -gt 0 && "${1}" != -* ]]; then
                    prune_max_gb="$1"
                    shift
                fi
                ;;
            --tmp) clean_tmp=1; shift ;;
            --dry-run|-n) dry_run=1; shift ;;
            -h|--help)
                echo "Usage: bash tools/flint.sh clean [--all] [--cache] [--prune-cache [MAX_GB]] [--tmp] [--dry-run]"
                echo "  Removes build/.flint-link-* staging directories, stale test/engine binaries, and .opt sidecars."
                echo "  --all                  Remove the entire build/ directory plus .mojo_cache & crashdb."
                echo "  --cache, -c            Clear .pixi/envs/default/share/max/cache/.mojo_cache & crashdb."
                echo "  --prune-cache [MAX_GB] LRU-prune .mojo_cache down to 75% of MAX_GB (default: FLINT_MOJO_CACHE_MAX_GB=16)."
                echo "  --tmp                  Remove stale >24h /tmp/flint-* temp directories owned by current user."
                echo "  --dry-run, -n          Print paths/sizes that would be removed without deleting."
                return 0
                ;;
            *)
                echo "[Flint Clean] ERROR: Unknown option '$1' (expected --all, --cache, --prune-cache, --tmp, --dry-run, or --help)." >&2
                return 2
                ;;
        esac
    done

    local py_flags=()
    [[ "$dry_run" -eq 1 ]] && py_flags+=(--dry-run)

    # If user explicitly asked ONLY for --cache / --prune-cache / --tmp (without --all), run those cleanly.
    if [[ "$clean_all" -eq 0 && ( "$clean_cache" -eq 1 || "$prune_cache" -eq 1 || "$clean_tmp" -eq 1 ) ]]; then
        if [[ "$clean_cache" -eq 1 ]]; then
            python3 "${ROOT}/tools/flint_cli.py" cache-prune --clear-all "${py_flags[@]+"${py_flags[@]}"}"
        elif [[ "$prune_cache" -eq 1 ]]; then
            python3 "${ROOT}/tools/flint_cli.py" cache-prune --max-gb "$prune_max_gb" "${py_flags[@]+"${py_flags[@]}"}"
        fi
        if [[ "$clean_tmp" -eq 1 ]]; then
            python3 "${ROOT}/tools/flint_cli.py" cache-prune --tmp-only "${py_flags[@]+"${py_flags[@]}"}"
        fi
        return 0
    fi

    local build_dir="${ROOT}/build"
    if [[ "$clean_all" -eq 1 ]]; then
        if [[ -d "$build_dir" ]]; then
            if [[ "$dry_run" -eq 1 ]]; then
                echo "[Flint Clean] (dry-run) Would remove: ${build_dir}"
            else
                rm -rf "$build_dir"
                echo "[Flint Clean] Removed ${build_dir}."
            fi
        else
            echo "[Flint Clean] ${build_dir} does not exist."
        fi
        python3 "${ROOT}/tools/flint_cli.py" cache-prune --clear-all "${py_flags[@]+"${py_flags[@]}"}"
        if [[ "$clean_tmp" -eq 1 ]]; then
            python3 "${ROOT}/tools/flint_cli.py" cache-prune --tmp-only "${py_flags[@]+"${py_flags[@]}"}"
        fi
        return 0
    fi

    if [[ ! -d "$build_dir" ]]; then
        echo "[Flint Clean] Nothing to clean (${build_dir} does not exist)."
        return 0
    fi

    local targets=()
    local p
    shopt -s nullglob dotglob
    for p in \
        "${build_dir}"/.flint-link-* \
        "${build_dir}"/.flint-cli-link-* \
        "${build_dir}"/.flint-stamp-* \
        "${build_dir}"/.e2e_opaque_* \
        "${build_dir}"/flint-* \
        "${build_dir}"/e2e_opaque_* \
        "${build_dir}"/*.opt \
        "${build_dir}"/v5 \
        "${build_dir}"/studio-tests \
        "${build_dir}"/studio-tests-o3 \
        "${build_dir}"/lab \
        "${build_dir}"/e2e_studio \
        "${build_dir}"/e2e_creative_3d \
        "${build_dir}"/shots \
        "${build_dir}"/pkgs \
        "${build_dir}"/cook_cache; do
        [[ -e "$p" || -L "$p" ]] && targets+=("$p")
    done
    shopt -u nullglob dotglob

    if [[ "${#targets[@]}" -eq 0 ]]; then
        echo "[Flint Clean] Nothing to clean in ${build_dir}."
        return 0
    fi
    if [[ "$dry_run" -eq 1 ]]; then
        echo "[Flint Clean] (dry-run) Would remove ${#targets[@]} item(s) under build/:"
        for p in "${targets[@]}"; do
            echo "  - ${p#${ROOT}/}"
        done
        return 0
    fi
    rm -rf "${targets[@]}"
    echo "[Flint Clean] Removed ${#targets[@]} stale build artifact(s) under build/."
}

if [[ "${FLINT_LIB_ONLY:-0}" == "1" ]]; then
    return 0 2>/dev/null || exit 0
fi

subcmd="${1:-help}"
shift || true
case "$subcmd" in
    sync)      cmd_sync "$@" ;;
    build)     cmd_build "$@" ;;
    compile-one)
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        compile_mojo "$@"
        ;;
    pkg-cache) cmd_pkg_cache "$@" ;;
    clean)     cmd_clean "$@" ;;
    run)     cmd_run "$@" ;;
    sketch)  cmd_sketch "$@" ;;
    gameplay-so) cmd_gameplay_so "$@" ;;
    engine-so) cmd_engine_so "$@" ;;
    character-course) cmd_character_course "$@" ;;
    prisma)
        resolve_mojo
        prisma_web=0
        case "${1:-}" in
            web|gallery) prisma_web=1 ;;
            preview|render)
                previous=
                for arg in "$@"; do
                    if [[ "$arg" == "--webgpu" || ( "$previous" == "--backend" && "$arg" == "webgpu" ) ]]; then
                        prisma_web=1
                    fi
                    previous=$arg
                done
                ;;
        esac
        if [[ "$prisma_web" == 1 ]]; then
            FLINT_MOJO_BIN="$MOJO_BIN" python3 "$ROOT/examples/prisma/build_wasm.py" >&2
        fi
        write_build_stamp "$MOJO_BIN"
        compile_mojo "${ROOT}/examples/prisma/main.mojo" "${ROOT}/build/flint-prisma" "-O3" >&2
        cd "$CALLER_PWD"
        exec "${ROOT}/build/flint-prisma" "$@"
        ;;
    model)
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        compile_mojo "${ROOT}/examples/model/main.mojo" "${ROOT}/build/flint-model" >&2
        cd "$CALLER_PWD"
        exec "${ROOT}/build/flint-model" "$@"
        ;;
    fern)
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        compile_mojo "${ROOT}/examples/fern/main.mojo" "${ROOT}/build/flint-fern" "-O3" ""
        (cd "$CALLER_PWD" && "${ROOT}/build/flint-fern" "$@")
        ;;
    pack)    cmd_pack "$@" ;;
    package) cmd_package "$@" ;;
    android-apk) cmd_package --target android-apk "$@" ;;
    ios-ipa)     cmd_package --target ios-ipa "$@" ;;
    check-physics-trig) verify_physics_detmath_trig "$@" ;;
    relay)   cmd_relay "$@" ;;
    test)    cmd_test "$@" ;;
    lab)     cmd_lab "$@" ;;
    studio)  cmd_studio "$@" ;;
    motion-editor) cmd_studio --motion "$@" ;;
    mcp)     cmd_mcp "$@" ;;
    doctor)  cmd_doctor "$@" ;;
    play)    cmd_play "$@" ;;
    play-cinderfall) cmd_play_cinderfall "$@" ;;
    world)   cmd_world "$@" ;;
    kms)     cmd_kms "$@" ;;
    kms3d)   cmd_kms3d "$@" ;;
    preview) cmd_preview "$@" ;;
    cycles)  cmd_cycles "$@" ;;
    first-art-edit) cmd_sketch "$ROOT/examples/sketches/learn/miniature_car.mojo" "$@" ;;
    art-review)
        cd "$CALLER_PWD"
        exec python3 "$ROOT/tools/art_review.py" "$@"
        ;;
    art-review-worker)
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        case "${1:-}" in
            renderer) compile_mojo "$ROOT/tools/render_sequence.mojo" "$ROOT/build/flint-render-sequence" ;;
            finisher) compile_mojo "$ROOT/examples/sketches/alder_pass/finish_overlook.mojo" "$ROOT/build/flint-alder-finish" "-O3" "$ROOT/examples/sketches/alder_pass" ;;
            clearance) compile_mojo "$ROOT/examples/sketches/alder_pass/check_trail.mojo" "$ROOT/build/flint-alder-clearance" "-O3" "$ROOT/examples/sketches/alder_pass" ;;
            *) exit 2 ;;
        esac >&2
        ;;
    render-sequence)
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        compile_mojo "${ROOT}/tools/render_sequence.mojo" "${ROOT}/build/flint-render-sequence" >&2
        cd "$CALLER_PWD"
        exec python3 "${ROOT}/tools/render_sequence.py" "${ROOT}/build/flint-render-sequence" "$@"
        ;;
    shot)    cmd_shot "$@" ;;
    gate)    cmd_gate "$@" ;;
    new)     cmd_new "$@" ;;
    help|--help|-h)
        if command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_cli.py" ]]; then
            python3 "${ROOT}/tools/flint_cli.py" help --format flint-sh
            exit $?
        fi
        echo "Flint Engine v5 CLI (Pure Mojo 1.3)"
        echo "Usage: bash tools/flint.sh <command>"
        ;;
    *)
        echo "[Flint] ERROR: Unknown subcommand '${subcmd}'." >&2
        if command -v python3 >/dev/null 2>&1 && [[ -f "${ROOT}/tools/flint_cli.py" ]]; then
            python3 "${ROOT}/tools/flint_cli.py" help --format flint-sh >&2
        else
            echo "Flint Engine v5 CLI (Pure Mojo 1.3)" >&2
            echo "Usage: bash tools/flint.sh <command>" >&2
        fi
        exit 2
        ;;
esac
