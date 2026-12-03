#!/usr/bin/env bash
# PHASES: m1,m2,m3,m4
# Tier 4 Scenario 5: Phase 4 Exit — `tools/flint.sh sketch` sub-second .so reload keeping host, camera & tweaks alive

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT
export PYTHONDONTWRITEBYTECODE=1

# shellcheck source=../common/creative_helpers.sh
source "${SCRIPT_DIR}/../common/creative_helpers.sh"

make_isolated_tmp "flint_t4_m4_sketch"

SKETCH_PID=""
_kill_descendants() {
    local pid="$1"
    local sig="${2:-TERM}"
    local child
    if command -v pgrep >/dev/null 2>&1; then
        while read -r child; do
            [[ -n "$child" ]] || continue
            _kill_descendants "$child" "$sig"
            kill "-${sig}" "$child" 2>/dev/null || true
        done < <(pgrep -P "$pid" 2>/dev/null || true)
    fi
}
_cleanup_sketch_proc() {
    if [[ -n "${SKETCH_PID:-}" ]]; then
        if kill -0 "$SKETCH_PID" 2>/dev/null || kill -0 -- "-${SKETCH_PID}" 2>/dev/null; then
            _kill_descendants "$SKETCH_PID" TERM
            kill -TERM -- "-${SKETCH_PID}" 2>/dev/null || true
            kill -TERM "$SKETCH_PID" 2>/dev/null || true
            local i
            for i in 1 2 3 4 5 6 7 8 9 10; do
                if ! kill -0 "$SKETCH_PID" 2>/dev/null; then
                    break
                fi
                sleep 0.05
            done
            _kill_descendants "$SKETCH_PID" KILL
            kill -KILL -- "-${SKETCH_PID}" 2>/dev/null || true
            kill -KILL "$SKETCH_PID" 2>/dev/null || true
            wait "$SKETCH_PID" 2>/dev/null || true
        fi
        SKETCH_PID=""
    fi
}
trap '_cleanup_sketch_proc; _e2e_cleanup_tmp' EXIT
trap '_cleanup_sketch_proc; exit 130' INT
trap '_cleanup_sketch_proc; exit 143' TERM

if ! resolve_mojo_env; then
    record_case_fail "t4_m4_sketch_host_and_cli_available" "resolve_mojo_env failed"
    record_case_fail "t4_m4_sketch_live_3plus_edits_reload_turnaround" "toolchain unavailable"
    record_case_fail "t4_m4_sketch_host_pid_camera_and_tweaks_preserved" "toolchain unavailable"
    record_case_fail "t4_m4_sketch_reload_renders_distinct_non_blank_pngs" "toolchain unavailable"
    print_creative_summary
fi

HOST_OK=0
CLI_OK=0
MISSING_REASONS=()

if resolve_sketch_host_bin; then
    HOST_OK=1
else
    MISSING_REASONS+=("flint-sketch-host / examples/sketch_host/main.mojo missing")
fi

SKETCH_HELP_OUT=""
SKETCH_HELP_RC=0
SKETCH_HELP_OUT="$(bash "${ROOT}/tools/flint.sh" sketch --help 2>&1)" || SKETCH_HELP_RC=$?
if grep -qE "Unknown command|Flint Engine v5 CLI|Usage: bash tools/flint\.sh <command>" <<<"$SKETCH_HELP_OUT" \
    || [[ -z "$SKETCH_HELP_OUT" && "$SKETCH_HELP_RC" -ne 0 ]]; then
    MISSING_REASONS+=("tools/flint.sh sketch subcommand not implemented (rc=${SKETCH_HELP_RC})")
else
    CLI_OK=1
fi

if [[ "$HOST_OK" -eq 0 || "$CLI_OK" -eq 0 ]]; then
    reason="Phase 4 sketch hot-reload pending M4: ${MISSING_REASONS[*]}"
    record_case_fail "t4_m4_sketch_host_and_cli_available" "$reason"
    record_case_fail "t4_m4_sketch_live_3plus_edits_reload_turnaround" "$reason"
    record_case_fail "t4_m4_sketch_host_pid_camera_and_tweaks_preserved" "$reason"
    record_case_fail "t4_m4_sketch_reload_renders_distinct_non_blank_pngs" "$reason"
    print_creative_summary
fi

record_case_pass "t4_m4_sketch_host_and_cli_available"

WS="${TMPD}/sketch_ws"
SHOTS_DIR="${WS}/shots"
STATE_LOG="${WS}/reload_state.log"
SKETCH_FILE="${WS}/art.mojo"
HOST_LOG="${WS}/sketch_host.log"
mkdir -p "$WS" "$SHOTS_DIR"

# Pre-seed tweaks.cfg with an explicit user override so we can verify preservation across reloads.
cat >"${WS}/tweaks.cfg" <<'CFG'
exposure = 1.85
spin_enabled = 1
CFG

write_sketch_version() {
    local ver="$1"
    local tmp_src="${WS}/art.mojo.tmp.$$"
    local color_rgb mood_name shape_scale
    case "$ver" in
        1)
            color_rgb="Vec3(0.88, 0.34, 0.22)"
            mood_name="golden_hour"
            shape_scale="1.0"
            ;;
        2)
            color_rgb="Vec3(0.18, 0.72, 0.88)"
            mood_name="neon_rain"
            shape_scale="1.35"
            ;;
        3)
            color_rgb="Vec3(0.68, 0.85, 0.28)"
            mood_name="stylized_meadow"
            shape_scale="0.72"
            ;;
        *)
            color_rgb="Vec3(0.92, 0.78, 0.24)"
            mood_name="moonlit_fog"
            shape_scale="1.55"
            ;;
    esac

    local v1_setup=""
    if [[ "$ver" -eq 1 ]]; then
        v1_setup=$'    _ = stage.tweak_load()\n    stage.set_camera(Vec3(5.2, 2.8, 6.4), Vec3(0.0, 0.5, 0.0), fov_deg=Float32(50.0))'
    fi

    cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.sketch import Stage3D, StageMaterial

def _box(hx: Float32, hy: Float32, hz: Float32) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(hx, hy, hz), bevel=Float32(0.05))
    return mb^.finish()

def _sphere(r: Float32) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=16, segments=24)
    return mb^.finish()

def _append_log(line: String):
    var cmd = "printf '%s\\n' '" + line + "' >> '${STATE_LOG}'"
    _ = external_call["system", Int32](cmd.as_c_string_span())

def _on_frame(mut stage: Stage3D, _dt: Float32):
    var marker = "${SHOTS_DIR}/v${ver}.png"
    var pid = Int(external_call["getpid", Int32]())
    var eye = stage.camera_eye()
    var exp_val = stage.tweak_get("exposure")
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
            + "|exposure="
            + String(exp_val)
        )

def build_scene():
    var stage = Stage3D("Sketch Live Cycle", width=320, height=180, mood="${mood_name}", headless=True)
    var mat = StageMaterial.pbr(${color_rgb}, roughness=Float32(0.32), metallic=Float32(0.25))
    var base_mat = StageMaterial.pbr(Vec3(0.45, 0.44, 0.42), roughness=Float32(0.75), metallic=Float32(0.0))
    _ = stage.add(_box(Float32(3.0), Float32(0.2), Float32(3.0)), base_mat, pos=Vec3(0.0, -0.5, 0.0))
    _ = stage.add(_sphere(Float32(0.85) * Float32(${shape_scale})), mat, pos=Vec3(0.0, 0.85, 0.0))
    _ = stage.point_light(Vec3(2.0, 3.5, 2.0), Vec3(1.0, 0.85, 0.65), intensity=Float32(18.0), radius=Float32(14.0))
    _ = stage.tweak_number("exposure", Float32(1.0), Float32(0.1), Float32(4.0), Float32(0.05))
    _ = stage.tweak_toggle("spin_enabled", False)
    _ = stage.tweak_int("captured_v${ver}", 0, 0, 1)
${v1_setup}
    stage.on_frame(_on_frame)
    stage.run()
MOJO
    # Keep the entry file untouched. Changing the imported scene module must reload
    # the live guest, including Stage3D types used by callbacks in that module.
    mv -f "$tmp_src" "${WS}/scene_build.mojo"
    if [[ "$ver" -eq 1 ]]; then
        cat >"$SKETCH_FILE" <<'MOJO'
from scene_build import build_scene

def main():
    build_scene()
MOJO
    fi
}

write_sketch_version 1

SKETCH_ARGS=("$SKETCH_FILE")
if grep -q -- "--headless" <<<"$SKETCH_HELP_OUT"; then
    SKETCH_ARGS+=("--headless")
fi

set -m
(
    cd "$WS" || exit 1
    export FLINT_HEADLESS=1
    exec bash "${ROOT}/tools/flint.sh" sketch "${SKETCH_ARGS[@]}" >"$HOST_LOG" 2>&1
) &
SKETCH_PID=$!
set +m

wait_for_version_marker() {
    local ver="$1"
    local deadline_s="${2:-25}"
    local marker="${SHOTS_DIR}/v${ver}.png"
    local end_sec=$((SECONDS + deadline_s))
    while true; do
        if ! kill -0 "$SKETCH_PID" 2>/dev/null; then
            return 2
        fi
        if [[ -s "$marker" ]] && grep -q "^ver=${ver}|" "$STATE_LOG" 2>/dev/null; then
            return 0
        fi
        if (( SECONDS >= end_sec )); then
            return 1
        fi
        sleep 0.05
    done
}

if ! wait_for_version_marker 1 30; then
    record_case_fail "t4_m4_sketch_live_3plus_edits_reload_turnaround" "initial sketch v1 did not initialize within 30s (log: $(tail -n 10 "$HOST_LOG" 2>/dev/null | tr '\n' ' '))"
    record_case_fail "t4_m4_sketch_host_pid_camera_and_tweaks_preserved" "v1 did not start"
    record_case_fail "t4_m4_sketch_reload_renders_distinct_non_blank_pngs" "v1 did not start"
    print_creative_summary
fi

reload_ok=1
reload_reason=""
for v in 2 3 4; do
    t_edit_start="$(python3 -B -c 'import time; print(time.monotonic())')"
    write_sketch_version "$v"
    if ! wait_for_version_marker "$v" 20; then
        reload_ok=0
        reload_reason="reload to v${v} timed out or host exited"
        break
    fi
    elapsed_s="$(python3 -B -c "import sys, time; dt = time.monotonic() - float(sys.argv[1]); print(f'{dt:.3f}'); sys.exit(0 if dt <= 5.0 else 1)" "$t_edit_start")" || {
        reload_ok=0
        reload_reason="reload v${v} took ${elapsed_s}s > 5.0s bound"
        echo "[INFO] sketch reload v$((v - 1))->v${v} turnaround=${elapsed_s}s"
        break
    }
    echo "[INFO] sketch reload v$((v - 1))->v${v} turnaround=${elapsed_s}s"
done

if [[ "$reload_ok" -eq 1 ]]; then
    record_case_pass "t4_m4_sketch_live_3plus_edits_reload_turnaround"
else
    record_case_fail "t4_m4_sketch_live_3plus_edits_reload_turnaround" "$reload_reason"
fi

# Verify host PID, camera eye, and TweakPanel exposure override stayed preserved across v1..v4
preserve_err=""
if ! preserve_err="$(python3 -B - "$STATE_LOG" <<'PY' 2>&1
import sys

lines = [ln.strip() for ln in open(sys.argv[1], encoding="utf-8") if ln.strip()]
by_ver: dict[int, dict[str, str]] = {}
for ln in lines:
    kv = dict(part.split("=", 1) for part in ln.split("|") if "=" in part)
    if "ver" in kv:
        by_ver[int(kv["ver"])] = kv

for v in (1, 2, 3, 4):
    if v not in by_ver:
        raise SystemExit(f"missing state log entry for v{v}")

pids = {by_ver[v]["pid"] for v in (1, 2, 3, 4)}
if len(pids) != 1:
    raise SystemExit(f"host PID changed across reloads: {pids!r}")

eyes = {by_ver[v]["eye"] for v in (1, 2, 3, 4)}
if len(eyes) != 1:
    raise SystemExit(f"camera pose drifted across reloads: {eyes!r}")
ex, ey, ez = [float(x) for x in by_ver[1]["eye"].split(",")]
if abs(ex - 5.2) > 0.05 or abs(ey - 2.8) > 0.05 or abs(ez - 6.4) > 0.05:
    raise SystemExit(f"unexpected camera eye {by_ver[1]['eye']}, expected ~5.2,2.8,6.4")

for v in (1, 2, 3, 4):
    exp_v = float(by_ver[v]["exposure"])
    if abs(exp_v - 1.85) > 0.02:
        raise SystemExit(f"TweakPanel override lost at v{v}: exposure={exp_v}, expected 1.85")
PY
)"; then
    record_case_fail "t4_m4_sketch_host_pid_camera_and_tweaks_preserved" "$preserve_err"
else
    record_case_pass "t4_m4_sketch_host_pid_camera_and_tweaks_preserved"
fi

# Verify PNG outputs across v1..v4 are valid, non-blank, and visibly differ across edits
png_ok=1
png_err=""
for v in 1 2 3 4; do
    p="${SHOTS_DIR}/v${v}.png"
    if ! validate_png_non_blank "$p" 160 90 8 >/dev/null 2>&1; then
        png_ok=0
        png_err="PNG v${v}.png missing or blank"
        break
    fi
    if [[ "$v" -gt 1 ]]; then
        prev="${SHOTS_DIR}/v$((v - 1)).png"
        if ! validate_png_diff "$prev" "$p" 0.01 >/dev/null 2>&1; then
            png_ok=0
            png_err="PNG v$((v - 1)).png vs v${v}.png did not visibly differ"
            break
        fi
    fi
done

if [[ "$png_ok" -eq 1 ]]; then
    record_case_pass "t4_m4_sketch_reload_renders_distinct_non_blank_pngs"
else
    record_case_fail "t4_m4_sketch_reload_renders_distinct_non_blank_pngs" "$png_err"
fi

print_creative_summary
