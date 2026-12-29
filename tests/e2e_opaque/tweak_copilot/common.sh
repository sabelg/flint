#!/usr/bin/env bash
# Shared toolchain, isolation, PNG validation, and reporting helpers for
# tests/e2e_opaque/test_tweak_copilot_e2e.sh

if [[ -z "${ROOT:-}" ]]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
export ROOT

PASS=${PASS:-0}
FAIL=${FAIL:-0}
SKIP=${SKIP:-0}
TOTAL=${TOTAL:-0}
MOJO_BIN="${MOJO_BIN:-}"

resolve_mojo_env() {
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
        return 0
    fi

    local candidate
    for candidate in \
        "${ROOT}/.pixi/envs/default" \
        "${ROOT}/../.pixi/envs/default" \
        "${HOME}/.pixi/envs/turbomojo"; do
        if [[ -x "${candidate}/bin/mojo" ]]; then
            export MOJO_PREFIX="$candidate"
            export MODULAR_HOME="${candidate}/share/max"
            export LD_LIBRARY_PATH="${candidate}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
            MOJO_BIN="${candidate}/bin/mojo"
            export MOJO="$MOJO_BIN"
            export MOJO_BIN
            return 0
        fi
    done

    if command -v mojo >/dev/null 2>&1; then
        MOJO_BIN="$(command -v mojo)"
        export MOJO="$MOJO_BIN"
        export MOJO_BIN
        return 0
    fi

    echo "[tweak_copilot_e2e] ERROR: Mojo 1.3 compiler not found." >&2
    return 1
}

ensure_build_stamp() {
    # Retired (#027): build stamps are embedded post-link and read via `flint.core.build_info`.
    return 0
}

should_run_case() {
    local case_id="$1"
    if [[ -z "${FILTER:-}" ]]; then
        return 0
    fi
    [[ "$case_id" == *"$FILTER"* ]]
}

pass_test() {
    local name="$1"
    PASS=$((PASS + 1))
    TOTAL=$((TOTAL + 1))
    echo "[PASS] ${name}"
}

fail_test() {
    local name="$1"
    local reason="${2:-assertion failed}"
    FAIL=$((FAIL + 1))
    TOTAL=$((TOTAL + 1))
    echo "[FAIL] ${name}: ${reason}" >&2
}

skip_baseline_test() {
    local name="$1"
    local requires="$2"
    SKIP=$((SKIP + 1))
    echo "[SKIP: BASELINE-ONLY] ${name} (requires ${requires})"
}

validate_png_dims() {
    local png_path="$1"
    local exp_w="$2"
    local exp_h="$3"
    python3 - "$png_path" "$exp_w" "$exp_h" <<'PY'
import struct, sys, zlib

path, exp_w, exp_h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(path, "rb") as f:
    data = f.read()

if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
    raise SystemExit(f"Invalid PNG signature in {path}")

pos = 8
ihdr = None
idat_chunks = []
saw_iend = False
while pos + 12 <= len(data):
    length = struct.unpack(">I", data[pos:pos + 4])[0]
    ctype = data[pos + 4:pos + 8]
    end = pos + 8 + length
    if end + 4 > len(data):
        raise SystemExit(f"Truncated PNG chunk {ctype!r} in {path}")
    payload = data[pos + 8:end]
    crc_stored = struct.unpack(">I", data[end:end + 4])[0]
    crc_calc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    if crc_stored != crc_calc:
        raise SystemExit(f"CRC mismatch on {ctype!r} in {path}")
    if ctype == b"IHDR":
        if len(payload) != 13:
            raise SystemExit(f"Bad IHDR length in {path}")
        w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
        ihdr = (w, h, bit_depth, color_type, comp, filt, interlace)
    elif ctype == b"IDAT":
        idat_chunks.append(payload)
    elif ctype == b"IEND":
        if len(payload) != 0:
            raise SystemExit(f"Non-empty IEND payload in {path}")
        if end + 4 != len(data):
            raise SystemExit(f"Trailing bytes after IEND in {path}: {len(data) - (end + 4)}")
        saw_iend = True
        break
    pos = end + 4

if ihdr is None:
    raise SystemExit(f"Missing IHDR in {path}")
w, h, bit_depth, color_type, _, _, interlace = ihdr
if exp_w > 0 and w != exp_w:
    raise SystemExit(f"Width mismatch in {path}: got {w}, expected {exp_w}")
if exp_h > 0 and h != exp_h:
    raise SystemExit(f"Height mismatch in {path}: got {h}, expected {exp_h}")
if w <= 0 or h <= 0:
    raise SystemExit(f"Non-positive PNG dims in {path}: {w}x{h}")
if bit_depth != 8 or color_type not in (2, 6):
    raise SystemExit(f"Unexpected PNG format ({bit_depth}, {color_type}) in {path}")
if interlace != 0:
    raise SystemExit(f"Unsupported interlaced PNG (interlace={interlace}) in {path}")
if not idat_chunks or not saw_iend:
    raise SystemExit(f"Missing IDAT/IEND in {path}")
raw = zlib.decompress(b"".join(idat_chunks))
if len(raw) == 0:
    raise SystemExit(f"Empty decompressed image in {path}")
expected_len = h * (1 + w * (4 if color_type == 6 else 3))
if len(raw) != expected_len:
    raise SystemExit(
        f"Unexpected PNG scanline byte count in {path}: got {len(raw)}, expected {expected_len}"
    )
PY
}

compile_mojo_harness() {
    local src="$1"
    local out_bin="$2"
    local opt="${3:--O3}"
    local log_path="$4"
    local tmp_bin="${out_bin}.tmp.$$"
    mkdir -p "$(dirname "$out_bin")"
    if "$MOJO_BIN" build -I "${ROOT}/src" -I "${ROOT}/tests" "$opt" --fp-mode contract=off --Werror "$src" -o "$tmp_bin" >"$log_path" 2>&1; then
        mv -f "$tmp_bin" "$out_bin"
        return 0
    fi
    rm -f "$tmp_bin"
    return 1
}

run_harness_and_aggregate() {
    local bin_path="$1"
    local tier_arg="$2"
    local filter_arg="$3"
    local timeout_secs="$4"
    local ws_dir="$5"
    local run_log="${ws_dir}/run.log"

    mkdir -p "$ws_dir" "${TMPD}/xdg_state"
    local -a cmd_args=("--tier" "$tier_arg")
    if [[ -n "$filter_arg" ]]; then
        cmd_args+=("--filter" "$filter_arg")
    fi

    local rc=0
    (
        cd "$ws_dir"
        env \
            XDG_STATE_HOME="${TMPD}/xdg_state" \
            FLINT_MOJO_BIN="$MOJO_BIN" \
            FLINT_AGENT="off" \
            FLINT_HEADLESS="1" \
            DISPLAY="" \
            WAYLAND_DISPLAY="" \
            timeout -k 5 "$timeout_secs" "$bin_path" "${cmd_args[@]}"
    ) >"$run_log" 2>&1 || rc=$?

    local line matched_any=0
    while IFS= read -r line; do
        case "$line" in
            "[PASS] "*)
                echo "$line"
                PASS=$((PASS + 1))
                TOTAL=$((TOTAL + 1))
                matched_any=1
                ;;
            "[FAIL] "*)
                echo "$line" >&2
                FAIL=$((FAIL + 1))
                TOTAL=$((TOTAL + 1))
                matched_any=1
                ;;
        esac
    done <"$run_log"

    if [[ "$rc" -ne 0 ]]; then
        if [[ "$matched_any" -eq 0 ]]; then
            local name
            name="$(basename "$bin_path")"
            fail_test "${name}_exec" "exit=${rc}; tail: $(tail -n 5 "$run_log" | tr '\n' ' ')"
        else
            # Print trailing diagnostic if non-zero exit wasn't already captured as a FAIL line
            if ! grep -q '^\[FAIL\] ' "$run_log"; then
                local name
                name="$(basename "$bin_path")"
                fail_test "${name}_exit" "exit=${rc}; tail: $(tail -n 5 "$run_log" | tr '\n' ' ')"
            fi
        fi
    fi
}
