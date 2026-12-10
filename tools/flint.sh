#!/usr/bin/env bash
set -euo pipefail

CALLER_PWD="$(pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MOJO_BIN=""
FLINT_FORCE_BUILD="${FLINT_FORCE_BUILD:-0}"
FLINT_BUILD_JOBS="${FLINT_BUILD_JOBS:-1}"

# Resolve Mojo 1.2 toolchain in current shell (never inside $(...) so exports persist)
resolve_mojo() {
    if [[ -n "${MOJO:-}" && -x "${MOJO}" ]]; then
        MOJO_BIN="${MOJO}"
        return
    fi
    local candidate_prefix
    for candidate_prefix in \
        "${ROOT}/.pixi/envs/default" \
        "${ROOT}/../.pixi/envs/default" \
        "${HOME}/.pixi/envs/turbomojo"; do
        if [[ -x "${candidate_prefix}/bin/mojo" ]]; then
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
    echo "[Flint] ERROR: Mojo 1.2 compiler not found. Run 'pixi install' or set MOJO=/path/to/mojo." >&2
    exit 1
}

read_flint_toml_value() {
    local file="$1"
    local section="$2"
    local key="$3"
    local skip_empty="${4:-0}"
    [[ -f "$file" ]] || return 1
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

compute_opt_tag() {
    local opt="${1:--O3}"
    local stamp_file="${ROOT}/src/flint/core/build_stamp.mojo"
    local stamp_sig="missing"
    if [[ -f "$stamp_file" ]]; then
        stamp_sig="$(sha256sum "$stamp_file" 2>/dev/null | awk '{print substr($1, 1, 16)}' || true)"
        [[ -n "$stamp_sig" ]] || stamp_sig="present"
    fi
    local opt_tag="${opt}|relinc_v1|werror=${FLINT_WERROR:-1}|fp=${FLINT_DETERMINISTIC_FP:-1}|strip=${FLINT_STRIP_SOURCE_PATHS:-0}"
    [[ "${FLINT_PACKAGE_LINE_TABLES:-0}" != 1 ]] || opt_tag+="|lines=1"
    opt_tag+="|stamp=${stamp_sig}"
    printf '%s' "$opt_tag"
}

is_binary_fresh() {
    local src="$1"
    local out="$2"
    local extra_inc="${3-__DEFAULT_TESTS__}"
    local opt="${4:--O3}"
    [[ "${FLINT_FORCE_BUILD:-0}" == "1" ]] && return 1
    [[ -x "$out" ]] || return 1
    [[ -f "${out}.opt" ]] || return 1
    local opt_tag
    opt_tag="$(compute_opt_tag "$opt")"
    local prev_opt
    prev_opt="$(cat "${out}.opt" 2>/dev/null || true)"
    [[ "$prev_opt" == "$opt_tag" ]] || return 1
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

compile_mojo() {
    local src="$1"
    local out="$2"
    local opt="${3:--O3}"
    local extra_inc="${4-__DEFAULT_TESTS__}"
    if is_binary_fresh "$src" "$out" "$extra_inc" "$opt"; then
        echo "[Flint] Up-to-date: ${out#${ROOT}/}"
        return 0
    fi
    local out_dir
    out_dir="$(dirname "$out")"
    mkdir -p "$out_dir"
    local stage_dir
    stage_dir="$(mktemp -d "${out_dir}/.flint-link-$(basename "$out")-XXXXXX")"
    local tmp="${stage_dir}/$(basename "$out")"
    local fp_args=()
    if [[ "${FLINT_DETERMINISTIC_FP:-1}" != "0" ]]; then
        fp_args=("--fp-mode" "contract=off")
    fi
    local werror_args=()
    if [[ "${FLINT_WERROR:-1}" != "0" ]]; then
        werror_args=("--Werror")
    fi
    local inc_args=("-I" "src")
    if [[ "$extra_inc" == "__DEFAULT_TESTS__" ]]; then
        inc_args+=("-I" "tests")
    elif [[ -n "$extra_inc" ]]; then
        local rel_extra="$extra_inc"
        [[ "$rel_extra" == "${ROOT}/"* ]] && rel_extra="${rel_extra#${ROOT}/}"
        inc_args+=("-I" "$rel_extra")
    fi
    # Auto-wire installed pure-Mojo packages (`flint pkg add` / `flint-lock.toml` -> `.flint/packages`).
    local added_pkg_dirs=""
    local cand_pkg
    for cand_pkg in "${CALLER_PWD}/.flint/packages" "${ROOT}/.flint/packages"; do
        if [[ -d "$cand_pkg" ]]; then
            local rel_pkg="$cand_pkg"
            [[ "$rel_pkg" == "${ROOT}/"* ]] && rel_pkg="${rel_pkg#${ROOT}/}"
            if [[ ":${added_pkg_dirs}:" != *":${rel_pkg}:"* ]]; then
                inc_args+=("-I" "$rel_pkg")
                added_pkg_dirs="${added_pkg_dirs}:${rel_pkg}"
            fi
        fi
    done
    local build_src="$src"
    if [[ "${FLINT_STRIP_SOURCE_PATHS:-0}" == "1" && "$src" == "${ROOT}/"* ]]; then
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
    if ! "$MOJO_BIN" build "$build_src" "${debug_args[@]}" -o "$tmp" "${inc_args[@]}" "$opt" "${fp_args[@]}" "${werror_args[@]}"; then
        rm -rf "$stage_dir"
        return 1  # also when called from an `if`, where `set -e` does not stop us
    fi
    chmod +x "$tmp"
    local opt_tmp="${stage_dir}/$(basename "$out").opt"
    local opt_tag
    opt_tag="$(compute_opt_tag "$opt")"
    printf '%s\n' "$opt_tag" > "$opt_tmp"
    mv -f "$tmp" "$out"
    mv -f "$opt_tmp" "${out}.opt"
    rm -rf "$stage_dir"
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
    mojo_ver="$("$mojo_bin" --version 2>/dev/null | awk '{print $2}' || echo "1.2.0")"
    local stamp_file="${ROOT}/src/flint/core/build_stamp.mojo"
    mkdir -p "${ROOT}/build"
    local tmp_stamp
    tmp_stamp="$(mktemp "${ROOT}/build/.flint-stamp-XXXXXX")"
    cat > "$tmp_stamp" <<EOF
"""Generated by tools/flint.sh — build provenance stamp."""
comptime BUILD_COMMIT: String = "${commit}"
comptime BUILD_DIRTY: Bool = ${dirty}
comptime BUILD_MOJO: String = "${mojo_ver}"
EOF
    if [[ -f "$stamp_file" ]] && cmp -s "$tmp_stamp" "$stamp_file"; then
        rm -f "$tmp_stamp"
        return
    fi
    chmod 0644 "$tmp_stamp"
    mv -f "$tmp_stamp" "$stamp_file"
}

cmd_sync() {
    bash "${ROOT}/tools/sync_from_deepsong.sh" "$@"
}

cmd_build() {
    resolve_mojo
    write_build_stamp "$MOJO_BIN"
    mkdir -p "${ROOT}/build" "${ROOT}/build/v5"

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
        build_srcs+=("${ROOT}/tests/test_flint.mojo" "${ROOT}/tests/test_embedded_ide.mojo" "${ROOT}/tests/test_hygiene_and_cooker.mojo")
        build_outs+=("${ROOT}/build/flint-test" "${ROOT}/build/flint-embedded-ide-test" "${ROOT}/build/flint-hygiene-cooker-test")
        build_labels+=("tests/test_flint.mojo -> build/flint-test" "tests/test_embedded_ide.mojo -> build/flint-embedded-ide-test" "tests/test_hygiene_and_cooker.mojo -> build/flint-hygiene-cooker-test")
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
    echo "[Flint] Building ${proj_name} (${proj_entry}) -> ${bin} ..."
    FLINT_WERROR="$eff_werror" FLINT_DETERMINISTIC_FP="$eff_det_fp" \
        compile_mojo "${CALLER_PWD}/${proj_entry}" "$bin" "-O3" "${CALLER_PWD}/src"
    cd "$CALLER_PWD"
    exec "$bin" "$@"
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
    local bin="$1" state_dir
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
        MOJO_PREFIX="${MOJO_PREFIX:-$(dirname -- "$mojo_dir")}" PATH="${mojo_dir}:${PATH}" "$bin"
    rm -rf "$state_dir"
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

# The motion editor (examples/motion) has a headless self-test: `--check` verifies wall
# placement, reverse seek, contact drift and timing crossings on a real GLB preset.
MOTION_FIXTURE="examples/motion/fixtures/hero_ledge.motion.json"

build_and_check_motion_editor() {
    resolve_mojo
    echo "[Flint] Building examples/motion/main.mojo -> build/flint-motion ..."
    compile_mojo "${ROOT}/examples/motion/main.mojo" "${ROOT}/build/flint-motion" "-O3" ""
    echo "[Flint] Motion editor self-test (${MOTION_FIXTURE} --check)..."
    "${ROOT}/build/flint-motion" "${ROOT}/${MOTION_FIXTURE}" --check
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
    local v5_bin
    for v5_bin in "${ROOT}"/build/v5/test_flint_v5_*; do
        [[ -x "$v5_bin" ]] || continue
        echo "[Flint] Running $(basename "$v5_bin")..."
        "$v5_bin"
    done
}

cmd_test() {
    local sub="${1:-}"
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
    if [[ "${1:-}" == "--motion" || "${1:-}" == "--combat" || "${1:-}" == "--room" ]]; then
        local tool="${1#--}"
        shift
        resolve_mojo
        write_build_stamp "$MOJO_BIN"
        local source="${ROOT}/examples/motion/main.mojo" binary="${ROOT}/build/flint-motion" include=""
        if [[ -f "${CALLER_PWD}/flint.toml" ]]; then
            local entry
            entry="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" studio "${tool}_entry" || true)"
            if [[ -n "$entry" ]]; then
                source="${CALLER_PWD}/$entry"
                binary="${CALLER_PWD}/build/flint-${tool}"
                include="${CALLER_PWD}/src"
            fi
        fi
        if [[ "$tool" != motion && -z "$include" ]]; then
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
    echo "============================================================"
    echo " FLINT ENGINE ENVIRONMENT DOCTOR (Pure Mojo 1.2)"
    echo "============================================================"

    # 1. Mojo 1.2 Compiler
    resolve_mojo
    local mojo_ver
    mojo_ver="$("$MOJO_BIN" --version 2>/dev/null || echo "unknown")"
    if [[ "$mojo_ver" == *"1.2"* ]]; then
        echo "  [OK]   Mojo 1.2 toolchain : ${MOJO_BIN} (${mojo_ver})"
    else
        echo "  [WARN] Mojo toolchain     : ${MOJO_BIN} (${mojo_ver} — expected 1.2.x)"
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

cmd_gate() {
    export FLINT_GATE_ACTIVE=1
    echo "============================================================"
    echo " FLINT ENGINE STANDALONE VERIFICATION GATE"
    echo "============================================================"
    cmd_sync --verify
    verify_no_orphan_tests
    echo "[Flint Gate] Verifying zero flint.ml imports in non-ML core subsystems (allowlist: src/flint/procedural/sdf_gpu.mojo)..."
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
        | grep -v "^${ROOT}/src/flint/procedural/sdf_gpu\.mojo:" || true)"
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
        test_flint_v5_bet_l_cinderfall_pkg; do
        [[ -x "${ROOT}/build/v5/${w2_suite}" ]] || { echo "[Flint Gate] ERROR: Live-Runtime suite build/v5/${w2_suite} missing from cmd_build all" >&2; return 1; }
    done
    [[ -x "${ROOT}/build/flint-cinderfall" ]] || { echo "[Flint Gate] ERROR: build/flint-cinderfall was not built" >&2; return 1; }
    "${ROOT}/build/flint-test"
    "${ROOT}/build/flint-embedded-ide-test"
    "${ROOT}/build/flint-hygiene-cooker-test"
    bash "${ROOT}/tests/test_studio_ide.sh"
    bash "${ROOT}/tests/test_studio_profile_compare.sh"
    build_studio_suites
    run_studio_suites
    build_and_run_studio_o3_suite
    build_and_check_motion_editor
    # Render all showcase & Studio headless shots before E2E and FLIP checks.
    mkdir -p "${ROOT}/build/shots"
    # Replay the profiler sample displayed in the Spark reference. Live timing digits
    # and the corresponding bar vary with host load even for identical scene pixels.
    "${ROOT}/build/flint-spark" --shots --profiler-sample-us 91 205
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
    local elf="$1" archive="$2" stage sha
    stage="$(mktemp -- "$archive/.flint-symbols-XXXXXX")" || return 1
    trap 'rm -f -- "$stage"' EXIT
    objcopy --only-keep-debug "$elf" "$stage" || return 1
    chmod 0600 -- "$stage" || return 1
    objcopy --strip-debug "$elf" || return 1
    sha="$(sha256sum -- "$elf" | cut -d' ' -f1)" || return 1
    mv -f -- "$stage" "$archive/$sha.debug"
)

cmd_package() {
    local out_dir=""
    local target=""
    local assets_dir=""
    local assets_explicit=0
    local proj_name=""
    local loose_assets=0 profile="" platform=linux opt=-O3 symbols_dir="" line_tables=0
    local profile_section=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help)
                echo "Usage: bash tools/flint.sh package [out_dir] [--profile NAME | --list-profiles] [--out <dir>] [--target <spark|world|studio|cycles|kms|kms3d|path.mojo>] [--assets <dir>] [--name <name>] [--loose-assets] [--symbols <private-dir>]"
                echo "  Builds a self-contained release bundle (bin/, lib/, assets.flpk, flint.toml, MANIFEST.txt, run.sh)."
                return 0
                ;;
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
                if [[ -z "$out_dir" ]]; then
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
            linux|windows-wsl2) ;;
            *) echo "Unsupported build platform: $platform" >&2; return 1 ;;
        esac
        [[ -z "$target" ]] || { echo "Project profiles use the project entry" >&2; return 1; }
        [[ -n "$out_dir" ]] || out_dir="$CALLER_PWD/build/packages/$profile"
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

    echo "[Flint Package] Building ${proj_name} (${src}) ..."
    mkdir -p "$(dirname "$build_bin")"
    FLINT_WERROR="$eff_werror" FLINT_DETERMINISTIC_FP="$eff_det_fp" FLINT_STRIP_SOURCE_PATHS="$((1 - line_tables))" FLINT_PACKAGE_LINE_TABLES="$line_tables" \
        compile_mojo "$src" "$build_bin" "$opt" "$extra_inc" || return 1

    cp -f "$build_bin" "${out_dir}/bin/${proj_name}"
    chmod 0755 "${out_dir}/bin/${proj_name}"
    if ! command -v chrpath >/dev/null 2>&1; then
        echo "[Flint Package] ERROR: 'chrpath' is required to rewrite ELF RUNPATH to '\$ORIGIN/../lib'." >&2
        return 1
    fi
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
    for so_name in libKGENCompilerRTShared.so libMSupportGlobals.so libAsyncRTRuntimeGlobals.so; do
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

    # A project's hot-reload gameplay library ships next to the runtime libraries, so a packaged
    # game loads the same gameplay code the editor ran.
    local gameplay_bundled=0 gp_entry_rel=""
    if [[ "$mode" == "project" ]]; then
        gp_entry_rel="$(read_flint_toml_value "${CALLER_PWD}/flint.toml" "project" "gameplay_entry" || true)"
        if [[ -n "$gp_entry_rel" ]]; then
            local gp_stamp_dirty="${FLINT_STAMP_DIRTY:-0}"
            [[ "${FLINT_GATE_ACTIVE:-0}" == "1" ]] || gp_stamp_dirty="1"
            FLINT_STAMP_DIRTY="$gp_stamp_dirty" FLINT_PACKAGE_LINE_TABLES="$line_tables" cmd_gameplay_so --release --out "${out_dir}/lib/gameplay.so" || return 1
            chrpath -r '$ORIGIN' "${out_dir}/lib/gameplay.so" >/dev/null
            chmod 0644 "${out_dir}/lib/gameplay.so"
            gameplay_bundled=1
        fi
    fi

    if [[ "$line_tables" == 1 ]]; then
        archive_package_symbols "$out_dir/bin/$proj_name" "$symbols_dir" || return 1
        if [[ "$gameplay_bundled" == 1 ]]; then
            archive_package_symbols "$out_dir/lib/gameplay.so" "$symbols_dir" || return 1
        fi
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
    if [[ "$platform" == windows-wsl2 ]]; then
        # Rebuild on a differently architected Windows PC using the same sources and lockfile.
        local kit
        kit="$(mktemp -d -- "$out_dir/.wsl-source.XXXXXX")"
        mkdir -p "$kit/engine" "$kit/game"
        cp -a "$ROOT/src" "$kit/engine/"
        cp "$ROOT/pixi.toml" "$ROOT/pixi.lock" "$kit/engine/"
        cp -a "$ROOT/licenses" "$kit/engine/"
        cp -a "$CALLER_PWD/src" "$kit/game/"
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
        cp "$ROOT/tools/run-wsl.sh" "$out_dir/run-wsl.sh"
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
    mojo_ver="$("$MOJO_BIN" --version 2>/dev/null | awk '{print $2}' || echo "1.2.0")"
    local bin_sha="unknown"
    if command -v sha256sum >/dev/null 2>&1; then
        bin_sha="$(sha256sum "${out_dir}/bin/${proj_name}" | awk '{print $1}')"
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
    local dest="${1:-}"
    if [[ -z "$dest" ]]; then
        echo "Usage: tools/flint.sh new <target_directory>" >&2
        exit 1
    fi
    if [[ "$dest" != /* ]]; then
        dest="${CALLER_PWD}/${dest}"
    fi
    mkdir -p -- "$dest"
    local scaffold_lock scaffold_path
    exec {scaffold_lock}<"$dest"
    flock -x "$scaffold_lock"
    for scaffold_path in flint.toml pixi.toml .gitignore README.md src/main.mojo src/gameplay.mojo assets/main.flscn tools/run.sh; do
        if [[ -e "$dest/$scaffold_path" || -L "$dest/$scaffold_path" ]]; then
            echo "[Flint] Existing project file would be overwritten: $dest/$scaffold_path" >&2
            return 1
        fi
    done
    for scaffold_path in src assets tools; do
        if [[ -L "$dest/$scaffold_path" || ( -e "$dest/$scaffold_path" && ! -d "$dest/$scaffold_path" ) ]]; then
            echo "[Flint] Project directory is occupied: $dest/$scaffold_path" >&2
            return 1
        fi
    done
    set -o noclobber
    mkdir -p -- "${dest}/src" "${dest}/assets" "${dest}/tools"
    local abs_dest app_name safe_app_name engine_commit
    abs_dest="$(cd "$dest" && pwd)"
    app_name="$(basename "$abs_dest")"
    safe_app_name="$(printf '%s' "$app_name" | sed 's/[&/\\]/\\&/g')"
    engine_commit="dev"
    if git -C "$ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
        engine_commit="$(git -C "$ROOT" rev-parse --short HEAD)"
    elif [[ -f "${ROOT}/src/flint/core/build_stamp.mojo" ]]; then
        engine_commit="$(awk -F'"' '/BUILD_COMMIT/{print $2; exit}' "${ROOT}/src/flint/core/build_stamp.mojo" || echo "dev")"
    fi

    cat > "${abs_dest}/flint.toml" <<EOF
[project]
name = "${app_name}"
version = "0.1.0"
entry = "src/main.mojo"
entry_scene = "assets/main.flscn"
gameplay_entry = "src/gameplay.mojo"
gameplay_output = "build/gameplay.so"

[engine]
flint_version = "5.0.0+${engine_commit}"
deterministic_fp = true
werror = true

[window]
title = "${app_name}"
width = 1280
height = 720
vsync = true

[physics]
fixed_hz = 60

[net]
tick_hz = 60
max_rollback_ticks = 8
mtu_bytes = 1180

[assets]
pack_output = "build/assets.flpk"

[agent]
# The AI agent behind Flint Studio's Agents panel: any ACP agent command. Left unset, Studio
# starts the first one on PATH (claude-agent-acp, claude-code-acp, gemini --experimental-acp,
# codex-acp, opencode acp). FLINT_AGENT overrides this; FLINT_AGENT=off turns agents off.
# command = "claude-agent-acp"
EOF

    cat > "${abs_dest}/assets/main.flscn" <<'EOF'
{
  "format": "flscn",
  "version": 2,
  "name": "main",
  "entities": [
    {
      "slot": 0,
      "parent": -1,
      "components": {
        "LocalTransform": {"translation": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [16.0, 1.0, 16.0]},
        "GlobalTransform": {"translation": [0.0, -0.5, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [16.0, 1.0, 16.0]},
        "RigidBodyComponent": {"motion_mode": 0, "mass": 0.0, "can_sleep": true},
        "ColliderComponent": {"shape": 2, "half_extents": [8.0, 0.5, 8.0], "is_trigger": false},
        "MeshRendererComponent": {"mesh_id": 0, "material_id": 0, "cast_shadows": true, "visible": true},
        "MaterialOverrideComponent": {"material_id": 0, "base_color": [0.18, 0.24, 0.34], "roughness": 0.82, "metallic": 0.05, "enabled": true},
        "StudioEntityMetaComponent": {"name": "Ground", "enabled": true}
      }
    },
    {
      "slot": 1,
      "parent": -1,
      "components": {
        "LocalTransform": {"translation": [0.0, 1.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.1, 1.1, 1.1]},
        "GlobalTransform": {"translation": [0.0, 1.2, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.1, 1.1, 1.1]},
        "RigidBodyComponent": {"motion_mode": 2, "mass": 1.0, "can_sleep": true},
        "ColliderComponent": {"shape": 2, "half_extents": [0.55, 0.55, 0.55], "is_trigger": false},
        "MeshRendererComponent": {"mesh_id": 0, "material_id": 0, "cast_shadows": true, "visible": true},
        "MaterialOverrideComponent": {"material_id": 0, "base_color": [0.95, 0.58, 0.16], "roughness": 0.28, "metallic": 0.25, "enabled": true},
        "StudioEntityMetaComponent": {"name": "Cube", "enabled": true}
      }
    },
    {
      "slot": 2,
      "parent": -1,
      "components": {
        "LocalTransform": {"translation": [6.0, 3.6, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        "GlobalTransform": {"translation": [6.0, 3.6, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        "CameraComponent": {"fov_y_deg": 55.0, "near_z": 0.10, "far_z": 250.0, "exposure": 1.0, "active": true, "look_target_offset": [-6.0, -2.6, -6.0]},
        "AudioListenerComponent": {"active": true},
        "StudioEntityMetaComponent": {"name": "MainCamera", "enabled": true}
      }
    },
    {
      "slot": 3,
      "parent": -1,
      "components": {
        "LocalTransform": {"translation": [4.0, 6.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        "GlobalTransform": {"translation": [4.0, 6.0, 4.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        "PointLightComponent": {"radiance": [12.0, 10.0, 8.0], "radius": 28.0, "enabled": true},
        "StudioEntityMetaComponent": {"name": "PointLight", "enabled": true}
      }
    },
    {
      "slot": 4,
      "parent": -1,
      "components": {
        "LocalTransform": {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        "GlobalTransform": {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
        "EnvironmentComponent": {"sun_dir": [0.378803, 0.797480, -0.458551], "sun_radiance": [3.2, 3.0, 2.7], "exposure": 1.0, "ibl_intensity": 1.0, "turbidity": 2.5, "enabled": true},
        "StudioEntityMetaComponent": {"name": "Environment", "enabled": true}
      }
    }
  ]
}
EOF

    cat > "${abs_dest}/pixi.toml" <<EOF
[workspace]
name = "${app_name}"
version = "0.1.0"
description = "Pure-Mojo 1.2 standalone game powered by Flint Engine v5"
channels = ["https://conda.modular.com/max", "conda-forge"]
platforms = ["linux-64", "linux-aarch64"]

[dependencies]
mojo = ">=1.2.0,<1.3"

[tasks]
play = "bash tools/run.sh"
EOF

    cat > "${abs_dest}/.gitignore" <<'EOF'
build/
dist/
.pixi/
*.flpk
*.flcook
*.png
EOF

    sed "s/__FLINT_APP_NAME__/${safe_app_name}/g" > "${abs_dest}/README.md" <<'EOF'
# __FLINT_APP_NAME__

Standalone Pure-Mojo 1.2 game project powered by **Flint Engine v5**.

## Quick Start
- Interactive run: `FLINT_ROOT=/path/to/flint bash tools/run.sh`
- Headless smoke test: `FLINT_ROOT=/path/to/flint bash tools/run.sh --headless-smoke`
- Headless PNG shot: `FLINT_ROOT=/path/to/flint bash tools/run.sh --shots --out build/shots/__FLINT_APP_NAME__.png`
- Pack assets: `bash /path/to/flint/tools/flint.sh pack`
- Live preview: `bash /path/to/flint/tools/flint.sh preview .`
- Release bundle: `bash /path/to/flint/tools/flint.sh package`

## Configuration
Edit `flint.toml` to configure `[project]`, `[engine]`, `[window]`, `[physics]`, `[net]`, and `[assets]`.
EOF

    cat > "${abs_dest}/tools/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLINT_ROOT="${FLINT_ROOT:-}"
if [[ -z "$FLINT_ROOT" ]]; then
    for cand in "${APP_ROOT}/../flint" "${HOME}/flint"; do
        if [[ -d "${cand}/src/flint" ]]; then
            FLINT_ROOT="$cand"
            break
        fi
    done
fi
if [[ -z "$FLINT_ROOT" || ! -d "${FLINT_ROOT}/src/flint" ]]; then
    echo "[Flint] ERROR: Set FLINT_ROOT=/path/to/flint before running." >&2
    exit 1
fi
mkdir -p "${APP_ROOT}/build"

MOJO_BIN="${MOJO:-}"
if [[ -z "$MOJO_BIN" ]]; then
    if [[ -x "${APP_ROOT}/.pixi/envs/default/bin/mojo" ]]; then
        PFX="${APP_ROOT}/.pixi/envs/default"
        export MOJO_PREFIX="$PFX"
        export MODULAR_HOME="${PFX}/share/max"
        export LD_LIBRARY_PATH="${PFX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        MOJO_BIN="${PFX}/bin/mojo"
    elif [[ -x "${FLINT_ROOT}/.pixi/envs/default/bin/mojo" ]]; then
        PFX="${FLINT_ROOT}/.pixi/envs/default"
        export MOJO_PREFIX="$PFX"
        export MODULAR_HOME="${PFX}/share/max"
        export LD_LIBRARY_PATH="${PFX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        MOJO_BIN="${PFX}/bin/mojo"
    else
        MOJO_BIN="mojo"
    fi
fi

_read_toml() {
    local sec="[$1]" k="$2"
    [[ -f "${APP_ROOT}/flint.toml" ]] || return 1
    awk -v sec="$sec" -v k="$k" '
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
            hdr = strip_toml_comment($0); gsub(/^[[:space:]]+|[[:space:]]+$/, "", hdr)
            in_sec = (hdr == sec); next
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
                    print val; found = 1; exit 0
                }
            }
        }
        END { if (!found) exit 1 }
    ' "${APP_ROOT}/flint.toml"
}

PROJ_NAME="$(_read_toml project name || basename "$APP_ROOT")"
PROJ_ENTRY="$(_read_toml project entry || echo "src/main.mojo")"
TOML_FLINT_VER="$(_read_toml engine flint_version || true)"
TOML_WERROR="$(_read_toml engine werror || echo "true")"
TOML_DET_FP="$(_read_toml engine deterministic_fp || echo "true")"
[[ -z "$PROJ_NAME" ]] && PROJ_NAME="$(basename "$APP_ROOT")"
[[ -z "$PROJ_ENTRY" ]] && PROJ_ENTRY="src/main.mojo"

_check_flint_version() {
    local pin="$1"
    pin="${pin#"${pin%%[![:space:]]*}"}"
    pin="${pin%"${pin##*[![:space:]]}"}"
    [[ -n "$pin" ]] || return 0
    local engine_commit="dev"
    if git -C "$FLINT_ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
        engine_commit="$(git -C "$FLINT_ROOT" rev-parse --short HEAD)"
    elif [[ -f "${FLINT_ROOT}/src/flint/core/build_stamp.mojo" ]]; then
        engine_commit="$(awk -F'"' '/BUILD_COMMIT/{print $2; exit}' "${FLINT_ROOT}/src/flint/core/build_stamp.mojo" || echo "dev")"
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
        echo "[Flint] ERROR: flint_version invalid '${pin}'." >&2
        return 1
    fi
    local maj="" min="0" pat="0" extra_ver=""
    IFS='.' read -r maj min pat extra_ver <<<"$ver_part"
    min="${min:-0}"
    pat="${pat:-0}"
    if [[ -z "$maj" || -n "$extra_ver" || ! "$maj" =~ ^[0-9]+$ || ! "$min" =~ ^[0-9]+$ || ! "$pat" =~ ^[0-9]+$ ]]; then
        echo "[Flint] ERROR: flint_version invalid '${pin}'." >&2
        return 1
    fi
    local eng_maj=5 eng_min=0 eng_pat=0 cmp=0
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
_check_flint_version "$TOML_FLINT_VER" || exit 1

BUILD_FLAGS=("-O3")
[[ "$TOML_DET_FP" != "false" ]] && BUILD_FLAGS+=("--fp-mode" "contract=off")
[[ "$TOML_WERROR" != "false" && "${FLINT_WERROR:-1}" != "0" ]] && BUILD_FLAGS+=("--Werror")

BIN="${APP_ROOT}/build/${PROJ_NAME}"
"$MOJO_BIN" build "${APP_ROOT}/${PROJ_ENTRY}" -o "$BIN" \
    -I "${FLINT_ROOT}/src" -I "${APP_ROOT}/src" \
    "${BUILD_FLAGS[@]}"
cd "$APP_ROOT"
exec "$BIN" "$@"
EOF
    chmod +x "${abs_dest}/tools/run.sh"

    sed "s/__FLINT_APP_NAME__/${safe_app_name}/g" > "${abs_dest}/src/main.mojo" <<'EOF'
"""Flint Engine v5 game: __FLINT_APP_NAME__.

`add_game_plugins` installs the full engine (physics, audio, animation, navigation, AI, assets and
the Vulkan renderer that Studio uses), so the level you build in Studio is the level you ship.
Gameplay code can live here as ECS systems, or in `src/gameplay.mojo` as a hot-reloadable `.so`
(`tools/flint.sh gameplay-so`, reloaded live in Studio's Play mode).
"""
from std.ffi import external_call
from std.math import atan2, cos, max, min, sin, sqrt
from std.sys import argv
from flint.app import (
    AppConfig,
    EngineApp,
    FrameTime,
    GameFlow,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
)
from flint.app.game_runtime import GameRuntimeConfig, add_game_plugins, register_game_codecs
from flint.app.hot_reload import HotReloadHost
from flint.app.settings import GameSettings
from flint.app.window_plugin import WindowStateResource
from flint.assets.image import write_png
from flint.assets.server import AssetServer
from flint.audio.server import AudioServer
from flint.core.build_info import check_flint_version_pin
from flint.core.jobs import JobPool
from flint.core.log import flush_log, start_log
from flint.core.math import Vec3
from flint.devtools.tweaks import TweakPanel
from flint.ecs import ParallelCommands, World, comp_hash64
from flint.input.input_map import ACTION_BOOL, InputContext, InputMap
from flint.input.plugin import InputStateResource
from flint.platform.kms import on_virtual_console
from flint.platform.os import (
    env_flag,
    env_value,
    file_size,
    get_time,
    is_directory,
    make_dirs,
    parent_directory,
    read_bytes,
)
from flint.render.font import SdfFont
from flint.render.plugin import CameraComponent, RenderPluginStateResource
from flint.render.render_world import RENDER_TIER_2_AAA_VISBUFFER_RT, ScalableRenderer
from flint.scene import ComponentRegistry, LocalTransform


struct GameConfig(Copyable, Movable):
    var app_name: String
    var entry_scene: String
    var gameplay_output: String
    var flint_version: String
    var window_title: String
    var window_width: Int
    var window_height: Int
    var vsync: Bool
    var fixed_hz: Int
    var net_tick_hz: Int
    var net_max_rollback_ticks: Int
    var net_mtu_bytes: Int
    var pack_output: String

    def __init__(out self):
        self.app_name = "__FLINT_APP_NAME__"
        self.entry_scene = "assets/main.flscn"
        self.gameplay_output = "build/gameplay.so"
        self.flint_version = ""
        self.window_title = "__FLINT_APP_NAME__"
        self.window_width = 1280
        self.window_height = 720
        self.vsync = True
        self.fixed_hz = 60
        self.net_tick_hz = 60
        self.net_max_rollback_ticks = 8
        self.net_mtu_bytes = 1180
        self.pack_output = "build/assets.flpk"


def _trim_ascii(bytes: Span[UInt8, _], start: Int, end: Int) -> String:
    var s = start
    var e = end
    while s < e and (bytes[s] == 32 or bytes[s] == 9):
        s += 1
    while e > s and (bytes[e - 1] == 32 or bytes[e - 1] == 9 or bytes[e - 1] == 13):
        e -= 1
    var out = List[UInt8](capacity=max(0, e - s))
    for i in range(s, e):
        out.append(bytes[i])
    return String(unsafe_from_utf8=out)


def _unquote(text: String) -> String:
    var b = text.as_bytes()
    var n = len(b)
    if n >= 2 and ((b[0] == 34 and b[n - 1] == 34) or (b[0] == 39 and b[n - 1] == 39)):
        var out = List[UInt8](capacity=n - 2)
        for i in range(1, n - 1):
            out.append(b[i])
        return String(unsafe_from_utf8=out)
    return text


def _parse_int(text: String, fallback: Int) -> Int:
    var b = text.as_bytes()
    var n = len(b)
    if n == 0:
        return fallback
    var i = 0
    var sign = 1
    if b[0] == 45:
        sign = -1
        i = 1
    if i >= n:
        return fallback
    var val = 0
    while i < n:
        if b[i] < 48 or b[i] > 57:
            return fallback
        val = val * 10 + Int(b[i] - 48)
        i += 1
    return sign * val


def _load_flint_toml() -> GameConfig:
    var cfg = GameConfig()
    var raw = read_bytes("flint.toml")
    if len(raw) == 0:
        return cfg^
    var section = String("")
    var assets_pack_output = String("")
    var project_pak_path = String("")
    var assets_pak_path = String("")
    var line_start = 0
    var n = len(raw)
    for idx in range(n + 1):
        if idx < n and raw[idx] != 10:
            continue
        var line_end = idx
        var quote_char: UInt8 = 0
        var escaped = False
        for c in range(line_start, line_end):
            var ch = raw[c]
            if quote_char == 0:
                if ch == 34 or ch == 39:
                    quote_char = ch
                    escaped = False
                elif ch == 35:
                    line_end = c
                    break
            else:
                if quote_char == 34 and escaped:
                    escaped = False
                elif quote_char == 34 and ch == 92:
                    escaped = True
                elif ch == quote_char:
                    quote_char = 0
        var trimmed = _trim_ascii(raw, line_start, line_end)
        line_start = idx + 1
        var tb = trimmed.as_bytes()
        if len(tb) == 0:
            continue
        if len(tb) >= 2 and tb[0] == 91 and tb[len(tb) - 1] == 93:
            section = _trim_ascii(tb, 1, len(tb) - 1)
            continue
        var eq_pos = -1
        for c in range(len(tb)):
            if tb[c] == 61:
                eq_pos = c
                break
        if eq_pos <= 0:
            continue
        var key = _trim_ascii(tb, 0, eq_pos)
        var val = _unquote(_trim_ascii(tb, eq_pos + 1, len(tb)))
        if section == "project":
            if key == "name" and val.byte_length() > 0:
                cfg.app_name = val
            elif key == "entry_scene" and val.byte_length() > 0:
                cfg.entry_scene = val
            elif key == "gameplay_output" and val.byte_length() > 0:
                cfg.gameplay_output = val
            elif key == "pak_path" and val.byte_length() > 0 and project_pak_path.byte_length() == 0:
                project_pak_path = val
        elif section == "engine" and key == "flint_version":
            cfg.flint_version = val
        elif section == "window":
            if key == "title" and val.byte_length() > 0:
                cfg.window_title = val
            elif key == "width":
                cfg.window_width = max(64, _parse_int(val, cfg.window_width))
            elif key == "height":
                cfg.window_height = max(64, _parse_int(val, cfg.window_height))
            elif key == "vsync":
                cfg.vsync = val == "true"
        elif section == "physics" and key == "fixed_hz":
            cfg.fixed_hz = max(1, _parse_int(val, cfg.fixed_hz))
        elif section == "net":
            if key == "tick_hz":
                cfg.net_tick_hz = max(1, _parse_int(val, cfg.net_tick_hz))
            elif key == "max_rollback_ticks":
                cfg.net_max_rollback_ticks = max(0, _parse_int(val, cfg.net_max_rollback_ticks))
            elif key == "mtu_bytes":
                cfg.net_mtu_bytes = max(256, _parse_int(val, cfg.net_mtu_bytes))
        elif section == "assets":
            if key == "pack_output" and val.byte_length() > 0 and assets_pack_output.byte_length() == 0:
                assets_pack_output = val
            elif key == "pak_path" and val.byte_length() > 0 and assets_pak_path.byte_length() == 0:
                assets_pak_path = val
    if assets_pack_output.byte_length() > 0:
        cfg.pack_output = assets_pack_output
    elif project_pak_path.byte_length() > 0:
        cfg.pack_output = project_pak_path
    elif assets_pak_path.byte_length() > 0:
        cfg.pack_output = assets_pak_path
    return cfg^


struct GameStateResource(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.game.GameStateResource")
    var headless: Bool
    var cam_yaw: Float32
    var cam_dist: Float32
    var cam_height: Float32
    var cam_init: Bool
    var init_yaw: Float32
    var init_dist: Float32
    var init_height: Float32
    var last_tweak_rev: Int
    var ui_font: SdfFont
    var ui_font_slot: Int

    def __init__(out self, headless: Bool, var ui_font: SdfFont = SdfFont(), ui_font_slot: Int = -1):
        self.headless = headless
        self.cam_yaw = Float32(0.785398)
        self.cam_dist = Float32(8.485281)
        self.cam_height = Float32(3.6)
        self.cam_init = False
        self.init_yaw = Float32(0.785398)
        self.init_dist = Float32(8.485281)
        self.init_height = Float32(3.6)
        self.last_tweak_rev = 0
        self.ui_font = ui_font^
        self.ui_font_slot = ui_font_slot


def _init_camera_tweaks(mut app: EngineApp, headless: Bool):
    var st_opt = app.resources.get_ptr_mut[GameStateResource]()
    var tw_opt = app.resources.get_ptr_mut[TweakPanel]()
    if not st_opt or not tw_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    ref tweaks = tw_opt.value()[unsafe_offset=0]
    var cams = app.world.query_entities(app.world.bit_for[CameraComponent]().union(app.world.bit_for[LocalTransform]()))
    for i in range(len(cams)):
        var cc = app.world.get_ptr[CameraComponent](cams[i])
        var lt = app.world.get_ptr[LocalTransform](cams[i])
        if not cc or not lt or not cc.value()[unsafe_offset=0].active:
            continue
        var p = lt.value()[unsafe_offset=0].translation
        state.init_dist = max(Float32(1.0), sqrt(p.x * p.x + p.z * p.z))
        state.init_yaw = atan2(p.z, p.x)
        state.init_height = p.y
        state.cam_dist = state.init_dist
        state.cam_yaw = state.init_yaw
        state.cam_height = state.init_height
        state.cam_init = True
        break
    _ = tweaks.number("camera.distance", state.init_dist, Float32(2.0), Float32(40.0), Float32(0.25))
    _ = tweaks.number("camera.height", state.init_height, Float32(0.5), Float32(20.0), Float32(0.25))
    _ = tweaks.number("camera.orbit_speed", Float32(1.5), Float32(0.1), Float32(6.0), Float32(0.1))
    _ = tweaks.toggle("camera.auto_orbit", False)
    _ = tweaks.action("camera.reset_view")
    if not headless:
        _ = tweaks.load()


def _sys_game_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Example gameplay: A/D (or arrows) orbit the scene camera; F6 opens the tweak panel; Esc quits."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[GameStateResource]()
    if not st_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt and ft_opt.value()[unsafe_offset=0].delta_seconds > Float32(0.0):
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds

    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    var panel_used = False
    var imap_opt = resources.get_ptr[InputMap]()
    if not state.headless:
        if imap_opt and imap_opt.value()[unsafe_offset=0].just_pressed("quit"):
            var win_opt = resources.get_ptr_mut[WindowStateResource]()
            if win_opt:
                win_opt.value()[unsafe_offset=0].request_close()
            return
        if tw_opt:
            var in_opt = resources.get_ptr_mut[InputStateResource]()
            if in_opt:
                var pointer_scale = Float32(1.0)
                var win_opt = resources.get_ptr[WindowStateResource]()
                if win_opt and win_opt.value()[unsafe_offset=0].width > 0:
                    pointer_scale = Float32(tw_opt.value()[unsafe_offset=0].canvas_w) / Float32(
                        win_opt.value()[unsafe_offset=0].width
                    )
                panel_used = tw_opt.value()[unsafe_offset=0].handle_input(
                    in_opt.value()[unsafe_offset=0].input, pointer_scale
                )

    var orbit = Float32(0.0)
    var orbit_speed = Float32(1.5)
    var camera_dirty = False
    if not state.headless and tw_opt:
        ref tw = tw_opt.value()[unsafe_offset=0]
        if tw.find("camera.orbit_speed") >= 0:
            orbit_speed = tw.get("camera.orbit_speed")
        if tw.fired("camera.reset_view"):
            state.cam_yaw = state.init_yaw
            state.cam_dist = state.init_dist
            state.cam_height = state.init_height
            _ = tw.set("camera.distance", state.init_dist)
            _ = tw.set("camera.height", state.init_height)
            camera_dirty = True
        if tw.on("camera.auto_orbit"):
            orbit += orbit_speed * dt
        if tw.revision != state.last_tweak_rev:
            state.last_tweak_rev = tw.revision
            if tw.find("camera.distance") >= 0:
                state.cam_dist = tw.get("camera.distance")
            if tw.find("camera.height") >= 0:
                state.cam_height = tw.get("camera.height")
            camera_dirty = True

    if not state.headless and not panel_used and imap_opt:
        ref imap = imap_opt.value()[unsafe_offset=0]
        if imap.is_down("orbit_left"):
            orbit -= orbit_speed * dt
        if imap.is_down("orbit_right"):
            orbit += orbit_speed * dt

    var cams = world.query_entities(world.bit_for[CameraComponent]().union(world.bit_for[LocalTransform]()))
    for i in range(len(cams)):
        var cc = world.get_ptr_mut[CameraComponent](cams[i])
        var lt = world.get_ptr_mut[LocalTransform](cams[i])
        if not cc or not lt or not cc.value()[unsafe_offset=0].active:
            continue
        if not state.cam_init:
            var p = lt.value()[unsafe_offset=0].translation
            state.init_dist = max(Float32(1.0), sqrt(p.x * p.x + p.z * p.z))
            state.init_yaw = atan2(p.z, p.x)
            state.init_height = p.y
            state.cam_dist = state.init_dist
            state.cam_yaw = state.init_yaw
            state.cam_height = state.init_height
            state.cam_init = True
        if orbit != Float32(0.0) or camera_dirty:
            state.cam_yaw += orbit
            var eye = Vec3(cos(state.cam_yaw) * state.cam_dist, state.cam_height, sin(state.cam_yaw) * state.cam_dist)
            lt.value()[unsafe_offset=0].translation = eye
            cc.value()[unsafe_offset=0].look_target_offset = Vec3(0.0, 0.8, 0.0) - eye
        break


def _sys_game_ui(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Emits `TweakPanel` into `RenderPluginStateResource.ui_draw_list` before `STAGE_LAST`."""
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr[GameStateResource]()
    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    var rps_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    var rend_opt = resources.get_ptr[ScalableRenderer]()
    if not st_opt or not tw_opt or not rps_opt or not rend_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]
    tw_opt.value()[unsafe_offset=0].render(
        rps_opt.value()[unsafe_offset=0].ui_draw_list,
        renderer.width,
        renderer.height,
        state.ui_font_slot,
        state.ui_font,
    )


def _setup_input(mut app: EngineApp, settings: GameSettings):
    var imap_opt = app.resources.get_ptr_mut[InputMap]()
    if not imap_opt:
        return
    ref imap = imap_opt.value()[unsafe_offset=0]
    _ = imap.register_action("orbit_left", ACTION_BOOL)
    _ = imap.register_action("orbit_right", ACTION_BOOL)
    _ = imap.register_action("quit", ACTION_BOOL)
    var ctx = InputContext("gameplay", priority=10)
    ctx.bind_key("orbit_left", 65)    # A
    ctx.bind_key("orbit_left", 263)   # Left
    ctx.bind_key("orbit_right", 68)   # D
    ctx.bind_key("orbit_right", 262)  # Right
    ctx.bind_key("quit", 256)         # Esc
    imap.add_context(ctx^)
    imap.push_context("gameplay")
    _ = settings.load_bindings(imap)  # the player's saved rebinding, if any


def _shutdown(mut app: EngineApp, mut gameplay: HotReloadHost) -> Int:
    if gameplay.is_loaded():
        _ = gameplay.unload(app.world, app.resources)
    _ = flush_log()
    app.shutdown()
    return 0


def _run_game() -> Int:
    var cfg = _load_flint_toml()
    var ver_check = check_flint_version_pin(cfg.flint_version)
    if not ver_check[0]:
        print("[" + cfg.app_name + "] ERROR: " + ver_check[1])
        return 1

    _ = start_log(cfg.app_name)
    var headless_smoke = False
    var shots_mode = False
    var out_png = String("")
    var args = argv()
    var ai = 1
    while ai < len(args):
        var a = String(args[ai])
        if a == "--smoke" or a == "--headless-smoke":
            headless_smoke = True
        elif a == "--shots":
            shots_mode = True
        elif a == "--out" and ai + 1 < len(args):
            out_png = String(args[ai + 1])
            ai += 1
        ai += 1

    var no_display = (
        env_flag("FLINT_HEADLESS")
        or (
            env_value("FLINT_BACKEND").byte_length() == 0
            and env_value("WAYLAND_DISPLAY").byte_length() == 0
            and env_value("DISPLAY").byte_length() == 0
            and not on_virtual_console()
        )
    )
    var effective_headless = headless_smoke or shots_mode or no_display

    # Player settings (resolution, volumes, bindings) live in this game's own user-data folder.
    var settings = GameSettings.load(cfg.app_name)
    if file_size(settings.path()) <= 0:
        settings.width = cfg.window_width
        settings.height = cfg.window_height
        settings.vsync = cfg.vsync

    # Packaged builds read from the .flpk pack first, then loose files under assets/.
    var assets = AssetServer(enable_watcher=not effective_headless)
    if file_size(cfg.pack_output) > 0:
        _ = assets.mount_flpk(cfg.pack_output)
    elif file_size("assets.flpk") > 0:
        _ = assets.mount_flpk("assets.flpk")
    if is_directory("assets", follow_symlinks=True):
        assets.loose_root = "assets"
        assets.index_loose_directory()

    var app_cfg = AppConfig(
        title=cfg.window_title,
        headless=effective_headless,
        fixed_hz=Float32(cfg.fixed_hz),
        enable_crash_handler=True,
    )
    var app = EngineApp(app_cfg^)
    app.insert_resource[AssetServer](assets^)  # AssetPlugin reuses this server and its mounts
    var w = settings.width if not effective_headless else cfg.window_width
    var h = settings.height if not effective_headless else cfg.window_height
    add_game_plugins(
        app,
        GameRuntimeConfig(
            title=cfg.window_title,
            width=w,
            height=h,
            headless=effective_headless,
            render_tier=RENDER_TIER_2_AAA_VISBUFFER_RT,
            hot_reload_assets=not effective_headless,
            vsync=settings.vsync,
        ),
    )
    var ui_font = SdfFont()
    var ui_font_slot = -1
    if not effective_headless:
        var rend_opt = app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            var loaded_font = (
                ui_font.load_msdf("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 40, 6)
                or ui_font.load_msdf("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 40, 6)
                or ui_font.load_msdf("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf", 40, 6)
                or ui_font.load_ttf("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 40, 6)
            )
            if loaded_font:
                ui_font_slot = rend_opt.value()[unsafe_offset=0].register_ui_font(ui_font)
                if ui_font_slot >= 0:
                    ui_font.mark_clean()
                else:
                    ui_font = SdfFont()
    app.insert_resource[GameStateResource](GameStateResource(effective_headless, ui_font^, ui_font_slot))
    app.insert_resource[TweakPanel](TweakPanel())
    app.insert_resource[GameFlow](GameFlow(game_id=cfg.app_name))
    app.insert_resource[GameSettings](settings.copy())  # a settings menu edits this; render scale applies live
    _ = app.add_system(STAGE_UPDATE, "game.update", _sys_game_update, exclusive=True)
    _ = app.add_system(STAGE_POST_UPDATE, "game.ui", _sys_game_ui, exclusive=True)
    _setup_input(app, settings)

    var reg = ComponentRegistry.with_builtins()
    register_game_codecs(reg)
    reg.ensure_registered_in_world(app.world)

    var loaded = False
    var srv_opt = app.resources.get_ptr_mut[AssetServer]()
    var flow_opt = app.resources.get_ptr_mut[GameFlow]()
    if srv_opt and flow_opt:
        loaded = flow_opt.value()[unsafe_offset=0].transition_to_scene(
            app.world, reg, srv_opt.value()[unsafe_offset=0], cfg.entry_scene
        )
    if not loaded:
        print("[" + cfg.app_name + "] ERROR: could not load entry_scene: " + cfg.entry_scene)
        _ = flush_log()
        app.shutdown()
        return 1

    _init_camera_tweaks(app, effective_headless)
    app.startup()
    var gameplay = HotReloadHost()
    var plugin_path = env_value("FLINT_GAMEPLAY_PLUGIN")
    var plugin_required = plugin_path.byte_length() > 0 or cfg.gameplay_output == "lib/gameplay.so"
    if plugin_path.byte_length() == 0:
        plugin_path = cfg.gameplay_output
    if plugin_required or file_size(plugin_path) > 0:
        if not gameplay.load_or_reload(plugin_path, app.world, app.resources):
            print("[" + cfg.app_name + "] ERROR: " + gameplay.last_error)
            _ = _shutdown(app, gameplay)
            return 1
    var au_opt = app.resources.get_ptr[AudioServer]()
    if au_opt:
        _ = settings.apply_audio(au_opt.value()[unsafe_offset=0])

    if effective_headless:
        var steps = 4 if headless_smoke else 2
        for _ in range(steps):
            var dt = Float32(1.0) / Float32(max(1, cfg.fixed_hz))
            if gameplay.is_loaded():
                _ = gameplay.step(app.world, app.resources, dt)
            app.step_one_frame(dt)
        var shot_target = out_png
        if shots_mode and shot_target.byte_length() == 0:
            shot_target = "build/shots/" + cfg.app_name + ".png"
        if shot_target.byte_length() > 0:
            var pdir = parent_directory(shot_target)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)
            var r_opt = app.resources.get_ptr[ScalableRenderer]()
            if r_opt:
                ref r = r_opt.value()[unsafe_offset=0]
                var px = r.readback_pixels()
                if not write_png(shot_target, px, r.width, r.height):
                    print("[" + cfg.app_name + "] ERROR: could not write screenshot: " + shot_target)
                    _ = _shutdown(app, gameplay)
                    return 1
            else:
                _ = _shutdown(app, gameplay)
                return 1
        print(
            "[" + cfg.app_name + "] Headless v5 frame loop OK ("
            + String(cfg.window_width) + "x" + String(cfg.window_height)
            + ", fixed_hz=" + String(cfg.fixed_hz)
            + ", entities=" + String(len(app.world.entities)) + ")."
        )
        return _shutdown(app, gameplay)

    var win_opt = app.resources.get_ptr_mut[WindowStateResource]()
    if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
        print("[" + cfg.app_name + "] No display available; exiting cleanly. Use '--headless-smoke' or '--shots'.")
        return _shutdown(app, gameplay)
    settings.apply_window(win_opt.value()[unsafe_offset=0])

    var last_t = get_time()
    while True:
        var wo = app.resources.get_ptr[WindowStateResource]()
        if not wo or not wo.value()[unsafe_offset=0].is_open():
            break
        var now = get_time()
        var dt = Float32(min(0.05, max(0.001, now - last_t)))
        last_t = now
        if gameplay.is_loaded():
            _ = gameplay.step(app.world, app.resources, dt)
        app.step_one_frame(dt)

    var live_opt = app.resources.get_ptr[GameSettings]()
    if live_opt:
        settings = live_opt.value()[unsafe_offset=0].copy()
    var im_opt = app.resources.get_ptr[InputMap]()
    if im_opt:
        _ = settings.save_bindings(im_opt.value()[unsafe_offset=0])
    _ = settings.save()
    return _shutdown(app, gameplay)


def main():
    var rc = _run_game()
    if rc != 0:
        external_call["exit", NoneType](Int32(rc))
EOF

    cat > "${abs_dest}/src/gameplay.mojo" <<'EOF'
"""Hot-reloadable gameplay plugin (`tools/flint.sh gameplay-so` builds build/gameplay.so).

Studio loads the .so in Play mode and reloads it when you rebuild, keeping the world. Put fast-
iterating gameplay rules here; `FlintPluginApiV2` (flint.app.hot_reload) is the API it may call.
"""
from flint.app.hot_reload import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2


@export("flint_plugin_api_version")
def flint_plugin_api_version() abi("C") -> UInt32:
    return FLINT_PLUGIN_API_VERSION


@export("flint_plugin_on_load")
def flint_plugin_on_load(api_ptr: Int, world_ptr: Int, res_ptr: Int, is_reload: Int32) abi("C") -> Int32:
    if api_ptr == 0 or world_ptr == 0:
        return Int32(-1)
    ref api = Pointer[FlintPluginApiV2, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]
    if not api.is_valid():
        return Int32(-2)
    return Int32(0)


@export("flint_plugin_on_step")
def flint_plugin_on_step(api_ptr: Int, world_ptr: Int, res_ptr: Int, dt: Float32) abi("C") -> Int32:
    if api_ptr == 0 or world_ptr == 0:
        return Int32(-1)
    return Int32(1)


@export("flint_plugin_on_unload")
def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi("C") -> None:
    pass
EOF
    echo "[Flint] Scaffolded new standalone Flint v5 project (with flint.toml) at: ${abs_dest}"
)

cmd_gameplay_so() {
    local opt="-O1"
    local out_override=""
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

    local fp_args=()
    if [[ "$eff_det_fp" != "0" ]]; then
        fp_args=("--fp-mode" "contract=off")
    fi
    local werror_args=()
    if [[ "$eff_werror" != "0" ]]; then
        werror_args=("--Werror")
    fi
    local inc_args=("-I" "${ROOT}/src")
    if [[ -d "${CALLER_PWD}/src" ]]; then
        inc_args+=("-I" "${CALLER_PWD}/src")
    fi

    resolve_mojo
    write_build_stamp "$MOJO_BIN"

    local out_dir tmp_base tmp_so
    out_dir="$(dirname "$out_so")"
    mkdir -p "$out_dir"
    tmp_base="$(mktemp "${out_dir}/.$(basename "$out_so").tmp.XXXXXX")"
    tmp_so="${tmp_base}.so"
    rm -f "$tmp_base"

    echo "[Flint] Building gameplay plugin ${gp_entry} -> ${out_so} (${opt}) ..."
    local debug_args=()
    [[ "${FLINT_PACKAGE_LINE_TABLES:-0}" != 1 ]] || debug_args=(-g1)
    if ! "$MOJO_BIN" build "$src_path" "${debug_args[@]}" --emit shared-lib -o "$tmp_so" "${inc_args[@]}" "$opt" "${fp_args[@]}" "${werror_args[@]}"; then
        rm -f "$tmp_so"
        echo "[Flint] ERROR: Failed to build gameplay plugin shared library." >&2
        return 1
    fi

    chmod 0755 "$tmp_so"
    mv -f "$tmp_so" "$out_so"
    echo "[Flint] Gameplay plugin built: ${out_so}"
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
    python3 -B "${ROOT}/tools/sketch_sources.py" signature "$1"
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
    local web_audio_wasm="" web_world_wasm="" web_custom_wgsl="" web_custom_shader="" web_room="" web_relay=""
    local headless_smoke=0
    local headless_arg=0
    local out_arg=""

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
                echo "  --web-runtime FILE   Run a Mojo frame callback in an offline interactive HTML file"
                echo "  --web                Export a sketch and its companion behavior and controls"
                echo "  --web-hosted         Stream full textures and dense terrain after the first view"
                echo "  --web-ui FILE        Include browser controls (default: adjacent <sketch>.web.html)"
                echo "  --audio-wasm FILE    Embed compiled wasm32 AudioWorklet .wasm module in web export"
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
    mkdir -p "${ROOT}/build/sketch"
    local so_path="${ROOT}/build/sketch/${stem}_$$.so"
    local wrap_dir
    wrap_dir="$(mktemp -d "${TMPDIR:-/tmp}/flint-sketch-wrap.XXXXXX")"
    local wrap_src="${wrap_dir}/${stem}_guest.mojo"
    local wasm_args=()
    if [[ -n "$web_runtime" ]]; then
        if ! python3 "$ROOT/tools/sketch_wasm.py" "$MOJO_BIN" "$web_runtime" "$wrap_dir/behavior.wasm"; then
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

    _compile_sketch_guest() {
        local next_so="${so_path}.next.so"
        local diag_log="${wrap_dir}/compile_diag.log"
        rm -f "$next_so" "$diag_log"
        if ! python3 -B "${ROOT}/tools/sketch_sources.py" stage "$art_abs" "$wrap_dir/modules" \
            || ! _flint_sketch_generate_wrapper "$art_abs" "$wrap_src"; then
            rm -f "$next_so"
            return 1
        fi
        if ! "$MOJO_BIN" build "$wrap_src" "${debug_args[@]}" --emit shared-lib -o "$next_so" \
            -I "$wrap_dir/modules" -I "${ROOT}/src" -I "$art_dir" "$opt" "${fp_args[@]}" "${werror_args[@]}" \
            2>"$diag_log"; then
            _flint_sketch_emit_diag "$diag_log" "$wrap_src" "$art_abs" "${wrap_dir}/modules" "$art_dir"
            rm -f "$next_so"
            return 1
        fi
        _flint_sketch_emit_diag "$diag_log" "$wrap_src" "$art_abs" "${wrap_dir}/modules" "$art_dir"
        chmod 0755 "$next_so"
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
    fi
    (cd "$CALLER_PWD" && exec "${host_command[@]}") &
    host_pid=$!

    local need_sig_check=0
    while true; do
        if ! kill -0 "$host_pid" 2>/dev/null; then
            local hrc=0
            wait "$host_pid" || hrc=$?
            host_pid=0
            trap - EXIT INT TERM
            _sketch_cleanup
            return "$hrc"
        fi
        need_sig_check=0
        if [[ "$use_inotify" -eq 1 ]]; then
            if ! kill -0 "$inotify_pid" 2>/dev/null; then
                use_inotify=0
                inotify_pid=0
                exec 3<&- 2>/dev/null || true
                sleep 0.25
                need_sig_check=1
            else
                local _ev=""
                if IFS= read -r -t 0.25 _ev <&3; then
                    while IFS= read -r -t 0.02 _ev <&3; do :; done
                    need_sig_check=1
                fi
            fi
        else
            sleep 0.25
            need_sig_check=1
        fi
        if [[ "$need_sig_check" -eq 1 ]]; then
            local cur_sig=""
            cur_sig="$(_flint_sketch_file_sig "$art_abs")"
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
        fi
    done
}

cmd_clean() {
    local clean_all=0
    local dry_run=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --all|-a) clean_all=1; shift ;;
            --dry-run|-n) dry_run=1; shift ;;
            -h|--help)
                echo "Usage: bash tools/flint.sh clean [--all] [--dry-run]"
                echo "  Removes build/.flint-link-* staging directories, stale test/engine binaries, and .opt sidecars."
                echo "  --all      Remove the entire build/ directory."
                echo "  --dry-run  Print paths that would be removed without deleting."
                return 0
                ;;
            *)
                echo "[Flint Clean] ERROR: Unknown option '$1' (expected --all, --dry-run, or --help)." >&2
                return 2
                ;;
        esac
    done

    local build_dir="${ROOT}/build"
    if [[ ! -d "$build_dir" ]]; then
        echo "[Flint Clean] Nothing to clean (${build_dir} does not exist)."
        return 0
    fi

    if [[ "$clean_all" -eq 1 ]]; then
        if [[ "$dry_run" -eq 1 ]]; then
            echo "[Flint Clean] (dry-run) Would remove: ${build_dir}"
        else
            rm -rf "$build_dir"
            echo "[Flint Clean] Removed ${build_dir}."
        fi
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

subcmd="${1:-help}"
shift || true
case "$subcmd" in
    sync)    cmd_sync "$@" ;;
    build)   cmd_build "$@" ;;
    clean)   cmd_clean "$@" ;;
    run)     cmd_run "$@" ;;
    sketch)  cmd_sketch "$@" ;;
    gameplay-so) cmd_gameplay_so "$@" ;;
    character-course) cmd_character_course "$@" ;;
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
    relay)   cmd_relay "$@" ;;
    test)    cmd_test "$@" ;;
    lab)     cmd_lab "$@" ;;
    studio)  cmd_studio "$@" ;;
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
    *)
        echo "Flint Engine v5 CLI (Pure Mojo 1.2)"
        echo "Usage: bash tools/flint.sh <command>"
        echo "  art-review ui         Open the shot review and landscape tools"
        echo "  first-art-edit        Repaint the miniature car"
        echo "  render-sequence JOB.json OUTPUT [--sample FRAME ... | --frames-only]"
        echo ""
        echo "Commands:"
        echo "  doctor               Check Mojo 1.2 toolchain, Vulkan ICD, Wayland/X11/KMS, Audio, evdev & inotify"
        echo "  lab <name|all> [--fast] Compile & run subsystem lab (physics|anim|render|audio_ui|net|world_stream|all)"
        echo "  studio --takes [take or recipe]     Preview and author motion, capture video and export BVH/GLB"
        echo "  studio --kimodo [PROMPT OUTPUT.bvh [FRAMES STEPS SEED]]   Generate SOMA motion"
        echo "  studio --compare A B [--text | --shot FILE]   Compare two frame captures"
        echo "  studio --capture TRACE | --build-profiles    Capture a running game or select a build"
        echo "  studio --moves                              Browse and rehearse project move presets"
        echo "  studio --ide-gui [FILE[:LINE[:COL]]]         Open the native TurboMojo desktop window"
        echo "  studio --ide [FILE[:LINE[:COL]]]             Open project source in TurboMojo"
        echo "  studio [...]         Launch the visual editor, or use --motion / --combat / --room PRESET.json"
        echo "  mcp [...]            Build and launch Flint Studio headless MCP v2 stdio server"
        echo "  build [target] [--force] [-j N] Compile standalone targets (or flint.toml project) with incremental skip"
        echo "  clean [--all] [--dry-run]       Remove build/.flint-link-* staging dirs and stale build outputs"
        echo "  gameplay-so [--fast|--debug|--release] [--out path.so]  Compile hot-reloadable gameplay .so plugin"
        echo "  run [...]            Build and run a scaffolded game project using flint.toml [project] entry"
        echo "  test [unit|e2e|v5|studio|--check-orphans] Build and run standalone Flint Engine verification suites"
        echo "  test e2e-studio [--all|--extended|runner args]  Studio e2e tiers (gate: 1; --extended: 2-4)"
        echo "  test e2e-creative-3d [runner args]              Creative 3D e2e tiers (tests/e2e_creative_3d)"
        echo "  test e2e-opaque [--strict|--tier N|--jobs N|--json]  Standalone opaque E2E suite (tests/e2e_opaque)"
        echo "  test e2e-all [--tier 1|all|--jobs N|--json]     Unified orchestration across all 4 E2E frameworks"
        echo "  test e2e-list [--suite S|--tier T|--json]       List discovered tests across all 4 E2E frameworks"
        echo "  play                 Launch interactive 'minimal_spark' 2D+3D showcase"
        echo "  play-cinderfall      Launch Cinderfall Keep 3D vertical slice (--shots/--headless-smoke)"
        echo "  sketch <art.mojo>    Hot-reload creative sketch (.so) with persistent window/camera/tweaks"
        echo "  preview <program>    Live preview: rebuild on save and swap window (spark|world|studio|cycles|emberwell|cinderfall|file|dir)"
        echo "  character-course [--capture|--frames|--recovery-bench]   Play, capture or benchmark the character"
        echo "  model RECIPE         Inspect and export a model recipe (--help for options)"
        echo "  fern IMAGE PREFIX    Bake an upright frond into near, medium and far GLBs"
        echo "  world [--shots]      Launch 512m x 512m AAA Vulkan Open-World sandbox"
        echo "  world --check-recovery [pack]  Verify 28 bridge falls and checkpoint round trips on CPU"
        echo "  kms [--probe]        Run bare-display DRM/KMS demo from a text console (no X11/Wayland)"
        echo "  kms3d                GPU 3D on the bare display via VK_KHR_display"
        echo "  cycles live|render|query ... Pure-Mojo TidalCycles-style live coding (docs/CYCLES.md)"
        echo "  pack <out.flpk> <files...> Bundle loose assets into a single .flpk VFS archive"
        echo "  package [out_dir] [...]    Build a self-contained release bundle (bin/, lib/, assets.flpk, flint.toml, run.sh)"
        echo "  relay [--udp-port N] [--ws-port N] [--ws-bridge] [--max-ticks N]  Run pure-Mojo UDP room relay & RFC 6455 WS bridge"
        echo "  shot                 Render deterministic headless PNG to build/shots/flint_spark.png"
        echo "  sync [deepsong_dir]  Harvest latest pure-Mojo libraries from Deepsong & run Zero-Leak Gate"
        echo "  gate                 Run full standalone verification gate (sync + build + unit/e2e/v5 + shot)"
        echo "  new <dir>            Scaffold a standalone Flint v5 game project with flint.toml"
        ;;
esac
