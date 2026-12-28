#!/usr/bin/env bash
# PHASES: m4
# Tier 1 Feature Coverage: Area A4 — flint.sh sketch Sub-Second Hot-Reload & flint-sketch-host (F18)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t1_m4_sketch_hr"

SKETCH_PID=""
SKETCH_PGID=""

_collect_sketch_tree_pids() {
    local root_pid="${1:-}"
    local target_pgid="${2:-}"
    local my_pid="$$"
    local my_pgid my_sid
    my_pgid="$(ps -o pgid= -p "$my_pid" 2>/dev/null | tr -d '[:space:]' || true)"
    my_sid="$(ps -o sess= -p "$my_pid" 2>/dev/null | tr -d '[:space:]' || true)"

    ps -eo pid=,ppid=,pgid=,sess=,stat= 2>/dev/null | awk \
        -v root="$root_pid" \
        -v tpgid="$target_pgid" \
        -v mypid="$my_pid" \
        -v mypgid="$my_pgid" \
        -v mysid="$my_sid" '
    {
        pid = $1 + 0
        ppid = $2 + 0
        pgid = $3 + 0
        sess = $4 + 0
        stat = $5
        if (pid <= 1 || pid == (mypid + 0)) next
        all_pids[++np] = pid
        p_ppid[pid] = ppid
        p_pgid[pid] = pgid
        p_sess[pid] = sess
        p_stat[pid] = stat
        children[ppid] = children[ppid] " " pid
    }
    END {
        if (root != "" && (root + 0) > 1 && (root + 0) != (mypid + 0)) {
            if ((root + 0) in p_stat) queue[++qt] = root + 0
        }
        if (tpgid != "" && (tpgid + 0) > 1 && (tpgid + 0) != (mypgid + 0) && (tpgid + 0) != (mysid + 0)) {
            for (i = 1; i <= np; i++) {
                pid = all_pids[i]
                if (p_pgid[pid] == (tpgid + 0) || p_sess[pid] == (tpgid + 0)) {
                    queue[++qt] = pid
                }
            }
        }
        for (qi = 1; qi <= qt; qi++) {
            cur = queue[qi]
            if (cur in seen) continue
            seen[cur] = 1
            if (p_stat[cur] !~ /^Z/) {
                out[++oc] = cur
            }
            n = split(children[cur], ch, " ")
            for (j = 1; j <= n; j++) {
                c = ch[j] + 0
                if (c > 1 && !(c in seen)) {
                    queue[++qt] = c
                }
            }
        }
        for (k = 1; k <= oc; k++) {
            print out[k]
        }
    }'
}

_cleanup_sketch_proc() {
    if [[ -z "${SKETCH_PID:-}" && -z "${SKETCH_PGID:-}" ]]; then
        return 0
    fi

    local my_pgid
    my_pgid="$(ps -o pgid= -p "$$" 2>/dev/null | tr -d '[:space:]' || true)"

    local -a tree_pids=()
    local pid
    while IFS= read -r pid; do
        [[ -n "$pid" ]] && tree_pids+=("$pid")
    done < <(_collect_sketch_tree_pids "${SKETCH_PID:-}" "${SKETCH_PGID:-}")

    if [[ -n "${SKETCH_PGID:-}" && "${SKETCH_PGID}" != "$my_pgid" ]]; then
        kill -TERM -- -"${SKETCH_PGID}" 2>/dev/null || true
    fi
    for pid in "${tree_pids[@]}"; do
        pkill -TERM -P "$pid" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true
    done

    local attempts=0
    while [[ "$attempts" -lt 20 ]]; do
        local -a alive_pids=()
        while IFS= read -r pid; do
            [[ -n "$pid" ]] && alive_pids+=("$pid")
        done < <(_collect_sketch_tree_pids "${SKETCH_PID:-}" "${SKETCH_PGID:-}")
        if [[ "${#alive_pids[@]}" -eq 0 ]]; then
            break
        fi
        sleep 0.05
        attempts=$((attempts + 1))
    done

    local -a stubborn_pids=()
    while IFS= read -r pid; do
        [[ -n "$pid" ]] && stubborn_pids+=("$pid")
    done < <(_collect_sketch_tree_pids "${SKETCH_PID:-}" "${SKETCH_PGID:-}")
    if [[ "${#stubborn_pids[@]}" -gt 0 ]]; then
        if [[ -n "${SKETCH_PGID:-}" && "${SKETCH_PGID}" != "$my_pgid" ]]; then
            kill -KILL -- -"${SKETCH_PGID}" 2>/dev/null || true
        fi
        for pid in "${stubborn_pids[@]}"; do
            pkill -KILL -P "$pid" 2>/dev/null || true
            kill -KILL "$pid" 2>/dev/null || true
        done
        sleep 0.05
    fi

    if [[ -n "${SKETCH_PID:-}" ]]; then
        wait "$SKETCH_PID" 2>/dev/null || true
    fi
    SKETCH_PID=""
    SKETCH_PGID=""
}

_on_exit_cleanup() {
    local rc=$?
    _cleanup_sketch_proc
    _e2e_cleanup_tmp
    return "$rc"
}

trap 'trap - INT TERM EXIT; _cleanup_sketch_proc; _e2e_cleanup_tmp; exit 130' INT
trap 'trap - INT TERM EXIT; _cleanup_sketch_proc; _e2e_cleanup_tmp; exit 143' TERM
trap '_on_exit_cleanup' EXIT

if ! resolve_mojo_env; then
    record_case_fail "m4_sketch_host_binary_builds" "resolve_mojo_env failed"
    print_creative_summary
fi

mkdir -p "${TMPD}/bin" "${TMPD}/sketch_cli/tmp" "${TMPD}/hr_live/shots"

HOST_READY=0
SKETCH_HELP_OUT=""

test_case_sketch_host_binary_builds() {
    if ! resolve_sketch_host_bin; then
        record_case_fail "m4_sketch_host_binary_builds" "resolve_sketch_host_bin failed (examples/sketch_host/main.mojo pending M4)"
        return
    fi

    local help_rc=0
    timeout -k 5 30 "$SKETCH_HOST_BIN" --help >"${TMPD}/host_help.log" 2>&1 || help_rc=$?
    if [[ "$help_rc" -ne 0 && "$help_rc" -ne 2 ]]; then
        record_case_fail "m4_sketch_host_binary_builds" "flint-sketch-host --help crashed (rc=${help_rc})"
        return
    fi

    local missing_rc=0
    timeout -k 5 30 "$SKETCH_HOST_BIN" "${TMPD}/nonexistent_guest.so" >"${TMPD}/host_missing.log" 2>&1 || missing_rc=$?
    if [[ "$missing_rc" -eq 0 || "$missing_rc" -ge 128 ]]; then
        record_case_fail "m4_sketch_host_binary_builds" "flint-sketch-host missing .so handling failed (rc=${missing_rc})"
        return
    fi

    local cli_help_rc=0
    SKETCH_HELP_OUT="$(timeout -k 5 30 bash "${ROOT}/tools/flint.sh" sketch --help 2>&1)" || cli_help_rc=$?
    if [[ "$cli_help_rc" -ne 0 && "$cli_help_rc" -ne 2 ]] || grep -qE '^Usage:.*tools/flint\.sh|Unknown command.*sketch' <<<"$SKETCH_HELP_OUT"; then
        record_case_fail "m4_sketch_host_binary_builds" "tools/flint.sh sketch --help unavailable (rc=${cli_help_rc})"
        return
    fi

    HOST_READY=1
    record_case_pass "m4_sketch_host_binary_builds"
}

CLI_SKETCH_READY=0

test_case_flint_sh_sketch_cli_compiles_guest_so() {
    local art="${TMPD}/sketch_cli/art.mojo"
    local shot_out="${TMPD}/sketch_cli/cli_shot.png"
    cat >"$art" <<'MOJO'
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.platform.os import list_directory, read_bytes, write_bytes
from flint.sketch import Stage3D, StageMaterial


def main():
    # Single-shot CLI runs remove their guest as soon as the host exits.
    # Save the loaded guest from this isolated project for the ELF check below.
    for entry in list_directory("build/sketch"):
        if entry.startswith("art_") and entry.endswith(".so"):
            var image = read_bytes("build/sketch/" + entry)
            _ = write_bytes("observed-guest.so", image)
    var stage = Stage3D("CLI Hot Sketch", width=320, height=180, mood="golden_hour", headless=True)
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(0.6, 0.6, 0.6), bevel=0.05)
    _ = stage.add(mb^.finish(), StageMaterial.pbr(Vec3(0.85, 0.42, 0.22), roughness=0.4))
    stage.frame_all()
    stage.run()
MOJO

    local rc=0
    local cli_log="${TMPD}/sketch_cli/flint_sketch.log"
    (
        cd "${TMPD}/sketch_cli"
        export TMPDIR="${TMPD}/sketch_cli/tmp"
        timeout -k 5 120 bash "${ROOT}/tools/flint.sh" sketch "$art" --shots --out "$shot_out" >"$cli_log" 2>&1
    ) || rc=$?

    if grep -qE '^Usage:|Unknown command.*sketch' "$cli_log" 2>/dev/null; then
        record_case_fail "m4_flint_sh_sketch_cli_compiles_guest_so" "tools/flint.sh sketch subcommand not implemented (pending M4)"
        return
    fi
    if [[ "$rc" -ne 0 ]]; then
        record_case_fail "m4_flint_sh_sketch_cli_compiles_guest_so" "tools/flint.sh sketch exited ${rc}: $(tail -n 10 "$cli_log" | tr '\n' ' ')"
        return
    fi

    local so_path="${TMPD}/sketch_cli/observed-guest.so"
    if [[ ! -s "$so_path" ]]; then
        record_case_fail "m4_flint_sh_sketch_cli_compiles_guest_so" "running guest did not save its library"
        return
    fi

    if ! python3 -B - "$so_path" <<'PY' >/dev/null 2>&1
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr = f.read(20)
assert len(hdr) >= 20 and hdr[:4] == b"\x7fELF"
assert struct.unpack("<H", hdr[16:18])[0] == 3
PY
    then
        record_case_fail "m4_flint_sh_sketch_cli_compiles_guest_so" "generated .so is not a valid ELF ET_DYN: ${so_path}"
        return
    fi

    if [[ ! -f "$shot_out" ]]; then
        record_case_fail "m4_flint_sh_sketch_cli_compiles_guest_so" "CLI sketch --shots --out did not produce ${shot_out}"
        return
    fi
    if ! validate_png_non_blank "$shot_out" 160 90 8 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m4_flint_sh_sketch_cli_compiles_guest_so" "CLI sketch shot failed validate_png_non_blank"
        return
    fi

    CLI_SKETCH_READY=1
    record_case_pass "m4_flint_sh_sketch_cli_compiles_guest_so"
}

WS="${TMPD}/hr_live"
SHOTS_DIR="${WS}/shots"
STATE_LOG="${WS}/state.log"
LIVE_ART="${WS}/live_art.mojo"
HOST_LOG="${WS}/sketch_host.log"

write_live_sketch_version() {
    local ver="$1"
    local tmp_src="${LIVE_ART}.tmp.$$"
    cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.sketch import Stage3D, StageMaterial


def _append_log(line: String):
    var cmd = "printf '%s\\n' '" + line + "' >> '${STATE_LOG}'"
    _ = external_call["system", Int32](cmd.as_c_string_span())


def _on_frame(mut stage: Stage3D, _dt: Float32):
    var marker = "${SHOTS_DIR}/v${ver}.png"
    var pid = Int(external_call["getpid", Int32]())
    var eye = stage.camera_eye()
    var gain_val = stage.tweak_get("scene.gain")
    if stage.tweak_get_int("captured_v${ver}") == 0:
        _ = stage.tweak_set("captured_v${ver}", Float32(1))
        _ = stage.capture_shot(marker)
        _append_log(
            "ver=${ver}|pid="
            + String(pid)
            + "|eye="
            + String(eye.x)
            + ","
            + String(eye.y)
            + ","
            + String(eye.z)
            + "|gain="
            + String(gain_val)
        )


def sketch_build(mut stage: Stage3D):
    stage.mood("overcast_studio")
    _ = stage.tweak_number("scene.gain", Float32(1.0), Float32(0.1), Float32(5.0), Float32(0.05))
    _ = stage.tweak_int("captured_v${ver}", 0, 0, 1)
    _ = stage.tweak_load()
    var mb = MeshBuilder()
MOJO
    if [[ "$ver" -eq 1 ]]; then
        cat >>"$tmp_src" <<'MOJO'
    mb.add_beveled_box(Vec3(), Vec3(0.8, 0.8, 0.8), bevel=Float32(0.05))
    _ = stage.add(mb^.finish(), StageMaterial.pbr(Vec3(0.92, 0.18, 0.15), roughness=Float32(0.45)))
    stage.set_camera(Vec3(0.5, 2.2, 4.4), Vec3(0.0, 0.2, 0.0), fov_deg=Float32(50.0))
MOJO
    else
        cat >>"$tmp_src" <<'MOJO'
    mb.add_ellipsoid(Vec3(), Vec3(0.95, 0.95, 0.95), rings=18, segments=28)
    _ = stage.add(mb^.finish(), StageMaterial.pbr(Vec3(0.15, 0.42, 0.95), roughness=Float32(0.30), metallic=Float32(0.25)))
MOJO
    fi
    cat >>"$tmp_src" <<'MOJO'
    stage.on_frame(_on_frame)


def main():
    var stage = Stage3D("HotReload Live", width=320, height=180, mood="overcast_studio", headless=True)
    sketch_build(stage)
    stage.run()
MOJO
    mv -f "$tmp_src" "$LIVE_ART"
}

wait_for_version_marker() {
    local ver="$1"
    local deadline_s="${2:-25}"
    local marker="${SHOTS_DIR}/v${ver}.png"
    # A single monotonic poller keeps interpreter startup and scheduling
    # overhead out of the hot path while the compiler and renderer share cores.
    python3 -B - "$SKETCH_PID" "$deadline_s" "$marker" "$STATE_LOG" "$ver" <<'PY_WAIT'
import os
import sys
import time

pid, timeout, marker, log, version = sys.argv[1:]
deadline = time.monotonic() + float(timeout)
prefix = f"ver={version}|"
while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        sys.exit(2)
    try:
        if os.path.getsize(marker) > 0:
            with open(log, encoding="utf-8") as state:
                if any(line.startswith(prefix) for line in state):
                    sys.exit(0)
    except FileNotFoundError:
        pass
    time.sleep(0.01)
sys.exit(1)
PY_WAIT
}

test_case_hotreload_live_session() {
    if [[ "$HOST_READY" -ne 1 || "$CLI_SKETCH_READY" -ne 1 ]]; then
        local reason="flint-sketch-host / tools/flint.sh sketch pending M4"
        record_case_fail "m4_hot_reload_preserves_camera_and_tweaks" "$reason"
        record_case_fail "m4_hot_reload_visual_output_changes" "$reason"
        record_case_fail "m4_hot_reload_failed_compile_keeps_previous_so" "$reason"
        record_case_fail "m4_sketch_reload_turnaround_latency" "$reason"
        return
    fi

    cat >"${WS}/tweaks.cfg" <<'CFG'
scene.gain = 3.25
CFG
    write_live_sketch_version 1

    local -a sketch_args=("$LIVE_ART")
    if grep -q -- "--headless" <<<"$SKETCH_HELP_OUT"; then
        sketch_args+=("--headless")
    fi

    if command -v setsid >/dev/null 2>&1; then
        setsid bash -c '
            cd "$1" || exit 1
            export TMPDIR="$1/tmp"
            mkdir -p "$TMPDIR"
            shift
            exec env FLINT_HEADLESS=1 bash "$@"
        ' _ "$WS" "${ROOT}/tools/flint.sh" sketch "${sketch_args[@]}" >"$HOST_LOG" 2>&1 &
    else
        python3 -B -c '
import os, sys
ws = sys.argv[1]
os.chdir(ws)
tmpdir = os.path.join(ws, "tmp")
os.makedirs(tmpdir, exist_ok=True)
os.environ["TMPDIR"] = tmpdir
os.environ["FLINT_HEADLESS"] = "1"
os.setsid()
os.execvp("bash", ["bash"] + sys.argv[2:])
' "$WS" "${ROOT}/tools/flint.sh" sketch "${sketch_args[@]}" >"$HOST_LOG" 2>&1 &
    fi
    SKETCH_PID=$!
    SKETCH_PGID="$SKETCH_PID"

    if ! wait_for_version_marker 1 30; then
        local tail_log
        tail_log="$(tail -n 8 "$HOST_LOG" 2>/dev/null | tr '\n' ' ' || true)"
        record_case_fail "m4_hot_reload_preserves_camera_and_tweaks" "sketch v1 did not start/render: ${tail_log}"
        record_case_fail "m4_hot_reload_visual_output_changes" "sketch v1 did not initialize"
        record_case_fail "m4_hot_reload_failed_compile_keeps_previous_so" "sketch v1 did not initialize"
        record_case_fail "m4_sketch_reload_turnaround_latency" "sketch v1 did not initialize"
        _cleanup_sketch_proc
        return
    fi

    # Inject a compile error; the persistent host process must remain alive with v1 loaded.
    local fail_marker="[Flint Sketch] Compile failed; keeping previous live sketch."
    local prev_fail_count=0
    if [[ -f "$HOST_LOG" ]]; then
        prev_fail_count="$(grep -Fc "$fail_marker" "$HOST_LOG" 2>/dev/null || true)"
        prev_fail_count="${prev_fail_count:-0}"
    fi
    cat >"$LIVE_ART" <<'MOJO'
def broken_sketch_syntax(((:
    return ???
MOJO
    local error_survived=1
    local fail_logged=0
    local wait_i=0
    while [[ "$wait_i" -lt 150 ]]; do
        if ! kill -0 "$SKETCH_PID" 2>/dev/null; then
            error_survived=0
            break
        fi
        local cur_fail_count=0
        if [[ -f "$HOST_LOG" ]]; then
            cur_fail_count="$(grep -Fc "$fail_marker" "$HOST_LOG" 2>/dev/null || true)"
            cur_fail_count="${cur_fail_count:-0}"
        fi
        if [[ "$cur_fail_count" -gt "$prev_fail_count" ]]; then
            fail_logged=1
            break
        fi
        sleep 0.1
        wait_i=$((wait_i + 1))
    done
    if [[ "$fail_logged" -ne 1 ]] || ! kill -0 "$SKETCH_PID" 2>/dev/null; then
        error_survived=0
    fi

    local t_start t_end turnaround_ms
    t_start="$(python3 -B -c 'import time; print(time.monotonic())')"
    write_live_sketch_version 2
    local v2_ok=0
    if wait_for_version_marker 2 20; then
        v2_ok=1
    fi
    t_end="$(python3 -B -c 'import time; print(time.monotonic())')"
    turnaround_ms="$(python3 -B -c "print(f'{($t_end - $t_start) * 1000.0:.2f}')")"

    _cleanup_sketch_proc

    if [[ "$error_survived" -eq 1 && "$v2_ok" -eq 1 ]]; then
        record_case_pass "m4_hot_reload_failed_compile_keeps_previous_so"
    else
        record_case_fail "m4_hot_reload_failed_compile_keeps_previous_so" "host exited on syntax error or failed v2 recovery (survived=${error_survived}, v2_ok=${v2_ok})"
    fi

    if [[ "$v2_ok" -ne 1 ]]; then
        record_case_fail "m4_hot_reload_preserves_camera_and_tweaks" "v2 reload did not complete"
        record_case_fail "m4_hot_reload_visual_output_changes" "v2 reload did not complete"
        record_case_fail "m4_sketch_reload_turnaround_latency" "v2 reload did not complete"
        return
    fi

    local preserve_err=""
    if ! preserve_err="$(python3 -B - "$STATE_LOG" <<'PY' 2>&1
import sys

lines = [ln.strip() for ln in open(sys.argv[1], encoding="utf-8") if ln.strip()]
by_ver: dict[int, dict[str, str]] = {}
for ln in lines:
    kv = dict(part.split("=", 1) for part in ln.split("|") if "=" in part)
    if "ver" in kv:
        by_ver[int(kv["ver"])] = kv

for v in (1, 2):
    if v not in by_ver:
        raise SystemExit(f"missing state log entry for v{v}")

if by_ver[1]["pid"] != by_ver[2]["pid"]:
    raise SystemExit(f"host PID changed across reload: {by_ver[1]['pid']} != {by_ver[2]['pid']}")

ex1, ey1, ez1 = [float(x) for x in by_ver[1]["eye"].split(",")]
ex2, ey2, ez2 = [float(x) for x in by_ver[2]["eye"].split(",")]
if abs(ex1 - ex2) > 0.05 or abs(ey1 - ey2) > 0.05 or abs(ez1 - ez2) > 0.05:
    raise SystemExit(f"camera pose drifted across hot reload: {by_ver[1]['eye']} -> {by_ver[2]['eye']}")

for v in (1, 2):
    gv = float(by_ver[v]["gain"])
    if abs(gv - 3.25) > 0.02:
        raise SystemExit(f"TweakPanel override lost at v{v}: gain={gv}, expected 3.25")
PY
)"; then
        record_case_fail "m4_hot_reload_preserves_camera_and_tweaks" "$preserve_err"
    else
        record_case_pass "m4_hot_reload_preserves_camera_and_tweaks"
    fi

    local v1_png="${SHOTS_DIR}/v1.png"
    local v2_png="${SHOTS_DIR}/v2.png"
    if validate_png_non_blank "$v1_png" 160 90 8 --ignore-alpha >/dev/null 2>&1 \
        && validate_png_non_blank "$v2_png" 160 90 8 --ignore-alpha >/dev/null 2>&1 \
        && validate_png_diff "$v1_png" "$v2_png" 0.05 --ignore-alpha >/dev/null 2>&1; then
        record_case_pass "m4_hot_reload_visual_output_changes"
    else
        record_case_fail "m4_hot_reload_visual_output_changes" "v1 vs v2 hot-reload PNGs did not differ sufficiently"
    fi

    if python3 -B -c "import sys; sys.exit(0 if float(sys.argv[1]) < 5000.0 else 1)" "$turnaround_ms"; then
        record_case_pass "m4_sketch_reload_turnaround_latency"
    else
        record_case_fail "m4_sketch_reload_turnaround_latency" "turnaround ms=${turnaround_ms} exceeded budget"
    fi
}

test_case_sketch_host_binary_builds
test_case_flint_sh_sketch_cli_compiles_guest_so
test_case_hotreload_live_session

print_creative_summary
