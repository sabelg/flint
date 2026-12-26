#!/usr/bin/env bash
# PHASES: m4
# Tier 2 Boundary & Negative E2E Suite: `flint.sh sketch` Hot-Reload & Art MCP v2 Bounds (Areas A4, A5)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${ROOT}/tests/e2e_creative_3d/common/creative_helpers.sh"

make_isolated_tmp "flint_t2_m4_sketch_mcp"
SKETCH_PID=""
SKETCH_PGID=""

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

    if [[ -n "${SKETCH_PID:-}" ]]; then
        _kill_descendants "$SKETCH_PID" TERM
    fi
    if [[ -n "${SKETCH_PGID:-}" && "${SKETCH_PGID}" != "$my_pgid" ]]; then
        kill -TERM -- -"${SKETCH_PGID}" 2>/dev/null || true
    fi
    for pid in "${tree_pids[@]}"; do
        pkill -TERM -P "$pid" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true
    done
    if [[ -n "${SKETCH_PID:-}" ]]; then
        kill -TERM "$SKETCH_PID" 2>/dev/null || true
    fi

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
        if [[ -n "${SKETCH_PID:-}" ]]; then
            _kill_descendants "$SKETCH_PID" KILL
        fi
        if [[ -n "${SKETCH_PGID:-}" && "${SKETCH_PGID}" != "$my_pgid" ]]; then
            kill -KILL -- -"${SKETCH_PGID}" 2>/dev/null || true
        fi
        for pid in "${stubborn_pids[@]}"; do
            pkill -KILL -P "$pid" 2>/dev/null || true
            kill -KILL "$pid" 2>/dev/null || true
        done
        if [[ -n "${SKETCH_PID:-}" ]]; then
            kill -KILL "$SKETCH_PID" 2>/dev/null || true
        fi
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
    record_case_fail "m4_toolchain" "resolve_mojo_env failed"
    print_creative_summary
fi

# ---------------------------------------------------------------------------
# Case 1 (A4): `flint.sh sketch` missing file / bad args exits non-zero cleanly
# ---------------------------------------------------------------------------
case_sketch_cli_missing_file_and_bad_args() {
    local out_noarg="" rc_noarg=0
    out_noarg="$(timeout -k 5 30 bash "${ROOT}/tools/flint.sh" sketch 2>&1)" || rc_noarg=$?
    if [[ "$rc_noarg" -eq 0 ]]; then
        record_case_fail "m4_sketch_cli_missing_file_and_bad_args" "flint.sh sketch with no args exited 0"
        return
    fi

    local missing_path="${TMPD}/does_not_exist_sketch.mojo"
    local out_missing="" rc_missing=0
    out_missing="$(timeout -k 5 30 bash "${ROOT}/tools/flint.sh" sketch "$missing_path" 2>&1)" || rc_missing=$?
    if [[ "$rc_missing" -eq 0 ]]; then
        record_case_fail "m4_sketch_cli_missing_file_and_bad_args" "flint.sh sketch on missing file exited 0"
        return
    fi
    if grep -q "Usage:" <<<"$out_missing"; then
        record_case_fail "m4_sketch_cli_missing_file_and_bad_args" "flint.sh sketch fell through to Usage (sketch subcommand pending M4)"
        return
    fi

    record_case_pass "m4_sketch_cli_missing_file_and_bad_args"
}

# ---------------------------------------------------------------------------
# Case 2 (A4): `flint.sh sketch` compile error keeps prior live .so + state & recovers on save
# ---------------------------------------------------------------------------
case_sketch_compile_error_keeps_prior_so_and_recovers() {
    if ! resolve_sketch_host_bin; then
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "failed resolving flint-sketch-host binary (pending M4)"
        return
    fi

    local sketch_help_out="" sketch_help_rc=0
    sketch_help_out="$(timeout -k 5 30 bash "${ROOT}/tools/flint.sh" sketch --help 2>&1)" || sketch_help_rc=$?
    if [[ "$sketch_help_rc" -ne 0 ]] || grep -q "Usage:.*tools/flint.sh" <<<"$sketch_help_out" || grep -q "Unknown command" <<<"$sketch_help_out"; then
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "flint.sh sketch subcommand not implemented (pending M4)"
        return
    fi

    local sketch_dir="${TMPD}/sketch_live"
    local shots_dir="${sketch_dir}/shots"
    local sketch_file="${sketch_dir}/art_live.mojo"
    local state_log="${sketch_dir}/reload_state.log"
    local hb_log="${sketch_dir}/v1_heartbeat.log"
    local host_log="${sketch_dir}/sketch_host.log"
    mkdir -p "$sketch_dir" "$shots_dir" "${sketch_dir}/tmp"

    cat >"${sketch_dir}/tweaks.cfg" <<'CFG'
exposure = 1.85
CFG

    _write_live_guest_sketch() {
        local ver="$1"
        local tmp_src="${sketch_dir}/art_live.mojo.tmp.$$"
        local color_rgb mood_name shape_expr
        if [[ "$ver" == "1" ]]; then
            color_rgb="Vec3(0.88, 0.34, 0.22)"
            mood_name="golden_hour"
            shape_expr="mb.add_beveled_box(Vec3(), Vec3(0.7, 0.7, 0.7), bevel=Float32(0.05))"
        else
            color_rgb="Vec3(0.18, 0.72, 0.90)"
            mood_name="neon_rain"
            shape_expr="mb.add_ellipsoid(Vec3(), Vec3(0.95, 0.95, 0.95), rings=16, segments=24)"
        fi
        cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.platform.os import append_bytes
from flint.sketch import Stage3D, StageMaterial

def _append_file(path: String, line: String):
    var buf = List[UInt8]()
    for b in line.as_bytes():
        buf.append(b)
    buf.append(UInt8(10))
    _ = append_bytes(path, buf)

def _on_frame(mut stage: Stage3D, _dt: Float32):
    var pid = Int(external_call["getpid", Int32]())
    var eye = stage.camera_eye()
    var exp_val = stage.tweak_get("exposure")
MOJO
        if [[ "$ver" == "1" ]]; then
            cat >>"$tmp_src" <<MOJO
    var hb = stage.tweak_get_int("hb_count") + 1
    _ = stage.tweak_set("hb_count", Float32(hb))
    if hb == 1 or hb % 5 == 0:
        _append_file("${hb_log}", "tick")
MOJO
        fi
        cat >>"$tmp_src" <<MOJO
    if stage.tweak_get_int("captured_v${ver}") == 0:
        _ = stage.tweak_set("captured_v${ver}", Float32(1))
        _ = stage.capture_shot("${shots_dir}/v${ver}.png")
        _append_file(
            "${state_log}",
            "ver=${ver}|pid="
            + String(pid)
            + "|eye="
            + String(eye.x)
            + ","
            + String(eye.y)
            + ","
            + String(eye.z)
            + "|exposure="
            + String(exp_val),
        )

def sketch_build(mut stage: Stage3D):
    stage.mood("${mood_name}")
    var mb = MeshBuilder()
    ${shape_expr}
    _ = stage.add(mb^.finish(), StageMaterial.pbr(${color_rgb}, roughness=Float32(0.35), metallic=Float32(0.25)), pos=Vec3(0.0, 0.6, 0.0))
    _ = stage.tweak_number("exposure", Float32(1.0), Float32(0.2), Float32(4.0), Float32(0.05))
    _ = stage.tweak_int("captured_v${ver}", 0, 0, 1)
MOJO
        if [[ "$ver" == "1" ]]; then
            cat >>"$tmp_src" <<'MOJO'
    _ = stage.tweak_int("hb_count", 0, 0, 1000000)
MOJO
        fi
        cat >>"$tmp_src" <<'MOJO'
    _ = stage.tweak_load()
MOJO
        if [[ "$ver" == "1" ]]; then
            cat >>"$tmp_src" <<'MOJO'
    stage.set_camera(Vec3(4.5, 2.5, 5.5), Vec3(0.0, 0.4, 0.0), fov_deg=Float32(50.0))
MOJO
        fi
        cat >>"$tmp_src" <<MOJO
    stage.on_frame(_on_frame)

def main():
    var stage = Stage3D("T2 M4 Sketch Bounds", width=320, height=180, mood="${mood_name}", headless=True)
    sketch_build(stage)
    stage.run()
MOJO
        mv -f "$tmp_src" "$sketch_file"
    }

    _wait_for_sketch_marker() {
        local ver="$1"
        local deadline_s="${2:-25}"
        local marker="${shots_dir}/v${ver}.png"
        local t_start t_now
        t_start="$(python3 -B -c 'import time; print(time.monotonic())')"
        while true; do
            if ! kill -0 "$SKETCH_PID" 2>/dev/null; then
                return 2
            fi
            if [[ -s "$marker" ]] && grep -q "^ver=${ver}|" "$state_log" 2>/dev/null; then
                return 0
            fi
            t_now="$(python3 -B -c 'import time; print(time.monotonic())')"
            if python3 -B -c "import sys; sys.exit(0 if ($t_now - $t_start) < $deadline_s else 1)"; then
                sleep 0.1
            else
                return 1
            fi
        done
    }

    _write_live_guest_sketch 1

    local -a sketch_args=("$sketch_file")
    if grep -q -- "--headless" <<<"$sketch_help_out"; then
        sketch_args+=("--headless")
    fi

    if command -v setsid >/dev/null 2>&1; then
        setsid bash -c '
            cd "$1" || exit 1
            tmpdir="$1/tmp"
            mkdir -p "$tmpdir"
            shift
            exec env TMPDIR="$tmpdir" FLINT_HEADLESS=1 bash "$@"
        ' _ "$sketch_dir" "${ROOT}/tools/flint.sh" sketch "${sketch_args[@]}" >"$host_log" 2>&1 &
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
' "$sketch_dir" "${ROOT}/tools/flint.sh" sketch "${sketch_args[@]}" >"$host_log" 2>&1 &
    fi
    SKETCH_PID=$!
    SKETCH_PGID="$SKETCH_PID"

    if ! _wait_for_sketch_marker 1 30; then
        _cleanup_sketch_proc
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "initial live sketch v1 failed to initialize (log: $(tail -n 8 "$host_log" 2>/dev/null | tr '\n' ' '))"
        return
    fi

    # Inject broken syntax atomically; persistent host must keep v1 .so running without exiting
    local tmp_bad="${sketch_dir}/art_live.mojo.bad.$$"
    cat >"$tmp_bad" <<'MOJO'
def broken_sketch_syntax(((:
    return ???
MOJO
    local hb_before=0
    hb_before="$(wc -l < "$hb_log" 2>/dev/null || echo 0)"
    mv -f "$tmp_bad" "$sketch_file"

    sleep 2.5
    if ! kill -0 "$SKETCH_PID" 2>/dev/null; then
        _cleanup_sketch_proc
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "flint.sh sketch host exited on syntax error instead of keeping prior .so alive"
        return
    fi
    local hb_after=0
    hb_after="$(wc -l < "$hb_log" 2>/dev/null || echo 0)"
    if [[ "$hb_after" -le "$hb_before" ]]; then
        _cleanup_sketch_proc
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "prior v1 .so stopped ticking after syntax error (${hb_before} -> ${hb_after})"
        return
    fi

    # Save valid v2 source and verify live host recovers, keeping PID, camera, and TweakPanel override
    _write_live_guest_sketch 2
    if ! _wait_for_sketch_marker 2 20; then
        _cleanup_sketch_proc
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "host failed to recover on valid v2 save (log: $(tail -n 8 "$host_log" 2>/dev/null | tr '\n' ' '))"
        return
    fi

    _cleanup_sketch_proc

    local preserve_err=""
    if ! preserve_err="$(python3 -B - "$state_log" <<'PY' 2>&1
import sys

by_ver = {}
for ln in open(sys.argv[1], encoding="utf-8"):
    ln = ln.strip()
    if not ln:
        continue
    kv = dict(part.split("=", 1) for part in ln.split("|") if "=" in part)
    if "ver" in kv:
        by_ver[int(kv["ver"])] = kv

for v in (1, 2):
    if v not in by_ver:
        raise SystemExit(f"missing state log entry for v{v}")
if by_ver[1]["pid"] != by_ver[2]["pid"]:
    raise SystemExit(f"host PID changed across error+recovery: {by_ver[1]['pid']} vs {by_ver[2]['pid']}")
if by_ver[1]["eye"] != by_ver[2]["eye"]:
    raise SystemExit(f"camera pose drifted across error+recovery: {by_ver[1]['eye']} vs {by_ver[2]['eye']}")
for v in (1, 2):
    exp_v = float(by_ver[v]["exposure"])
    if abs(exp_v - 1.85) > 0.02:
        raise SystemExit(f"TweakPanel override lost at v{v}: exposure={exp_v}, expected 1.85")
PY
    )"; then
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "$preserve_err"
        return
    fi

    if ! validate_png_non_blank "${shots_dir}/v1.png" 64 64 4 --ignore-alpha >/dev/null 2>&1 \
        || ! validate_png_non_blank "${shots_dir}/v2.png" 64 64 4 --ignore-alpha >/dev/null 2>&1 \
        || ! validate_png_diff "${shots_dir}/v1.png" "${shots_dir}/v2.png" 0.01 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "m4_sketch_compile_error_keeps_prior_so_and_recovers" "v1 vs v2 recovered PNGs invalid or unchanged"
        return
    fi

    record_case_pass "m4_sketch_compile_error_keeps_prior_so_and_recovers"
}

# ---------------------------------------------------------------------------
# Case 5 (A5): `scene.batch_apply` single-approval-gate under MCP_GATE_MUTATING
# ---------------------------------------------------------------------------
case_mcp_batch_apply_single_approval_gate() {
    mkdir -p "${TMPD}/bin"
    local gate_src="${TMPD}/gate_batch_probe.mojo"
    local gate_bin="${TMPD}/bin/gate_batch_probe"

    cat >"$gate_src" <<'MOJO'
from flint.assets.server import AssetServer
from flint.core.jobs import JobPool
from flint.devtools.mcp_v2 import MCP_GATE_MUTATING, McpServerV2
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.studio import FlintStudioState

def main() raises:
    var studio = FlintStudioState(
        headless=True,
        render_tier=RENDER_TIER_0_HEADLESS_SIMD,
        width=160,
        height=120,
        worker_threads=0,
    )
    var assets = AssetServer()
    var pool = JobPool()
    var mcp = McpServerV2(workspace_root=".")

    var init_resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t2_gate_probe","version":"1.0"}}}',
        studio,
        assets,
        pool,
    )
    if init_resp.find('"protocolVersion":"2025-06-18"').or_else(-1) < 0:
        raise Error("initialize did not negotiate protocolVersion 2025-06-18: " + init_resp)

    var list_resp = mcp.handle_jsonrpc(
        '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}',
        studio,
        assets,
        pool,
    )
    if list_resp.find("scene.batch_apply").or_else(-1) < 0:
        raise Error("scene.batch_apply missing from tools/list (M4 pending)")

    mcp.set_gate_mode(MCP_GATE_MUTATING)
    _ = mcp.take_tool_events()

    var batch_args = '{"ops":[{"tool":"ecs.spawn_entity","arguments":{"name":"GateBox1","position":[0,0,0]}},{"tool":"ecs.spawn_entity","arguments":{"name":"GateBox2","position":[2,0,0]}},{"tool":"scene.set_mood","arguments":{"mood":"neon_rain"}}]}'
    var batch_req = '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene.batch_apply","arguments":' + batch_args + '}}'

    # 1. Must block ONCE with approval_required=true and zero entities spawned
    var count_before = studio.live_entity_count()
    var blocked = mcp.handle_jsonrpc(batch_req, studio, assets, pool)
    if blocked.find("approval_required").or_else(-1) < 0:
        raise Error("scene.batch_apply was not gated under MCP_GATE_MUTATING: " + blocked)
    if studio.live_entity_count() != count_before:
        raise Error("blocked scene.batch_apply mutated entity count")
    var evs_blocked = mcp.take_tool_events()
    if len(evs_blocked) != 1 or not evs_blocked[0].blocked_by_gate:
        raise Error("expected single blocked McpToolEvent for scene.batch_apply")

    # 2. Single one-shot approval must execute ALL ops in batch without re-gating
    mcp.allow_tool_once("scene.batch_apply", batch_args)
    var batch_req2 = '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene.batch_apply","arguments":' + batch_args + '}}'
    var approved = mcp.handle_jsonrpc(batch_req2, studio, assets, pool)
    if approved.find("approval_required").or_else(-1) >= 0 or approved.find('"isError":false').or_else(-1) < 0 or approved.find('"ok":true').or_else(-1) < 0:
        raise Error("approved scene.batch_apply did not execute cleanly: " + approved)
    var evs_approved = mcp.take_tool_events()
    if len(evs_approved) < 1 or evs_approved[0].blocked_by_gate:
        raise Error("expected non-blocked McpToolEvent for approved scene.batch_apply")
    if studio.live_entity_count() != count_before + 2:
        raise Error("approved scene.batch_apply did not apply both spawned entities")

    # 3. Single-use approval must be consumed; calling again must block
    var batch_req3 = '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"scene.batch_apply","arguments":' + batch_args + '}}'
    var blocked_again = mcp.handle_jsonrpc(batch_req3, studio, assets, pool)
    if blocked_again.find("approval_required").or_else(-1) < 0:
        raise Error("second scene.batch_apply after one-shot approval was not gated")

    studio.shutdown()
MOJO

    if ! timeout -k 5 300 "$MOJO_BIN" build -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror "$gate_src" -o "$gate_bin" >"${TMPD}/gate_probe.compile.log" 2>&1; then
        record_case_fail "m4_mcp_batch_apply_single_approval_gate" "failed compiling gate_batch_probe.mojo: $(tail -n 6 "${TMPD}/gate_probe.compile.log" 2>/dev/null | tr '\n' ' ')"
        return
    fi

    local out="" rc=0
    out="$(timeout -k 5 120 "$gate_bin" 2>&1)" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        record_case_fail "m4_mcp_batch_apply_single_approval_gate" "probe failed (rc=${rc}): ${out}"
        return
    fi

    record_case_pass "m4_mcp_batch_apply_single_approval_gate"
}

# ---------------------------------------------------------------------------
# Cases 3, 4, 6, 7 (A5): Studio --mcp-stdio Art MCP v2 Boundary & Negative Suite
# ---------------------------------------------------------------------------
run_art_mcp_stdio_cases() {
    if ! resolve_bin "flint-studio" "studio"; then
        for cname in \
            "m4_mcp_invalid_art_tool_args_preserve_server" \
            "m4_mcp_batch_apply_atomic_rollback_and_undo" \
            "m4_mcp_capture_viewport_sandbox_traversal" \
            "m4_mcp_capture_viewport_extreme_dims_clamped"; do
            record_case_fail "$cname" "failed resolving flint-studio binary"
        done
        return
    fi
    local studio_bin="$RESOLVED_BIN"

    local ws="${TMPD}/mcp_ws"
    local outside="${TMPD}/outside_mcp"
    mkdir -p "${ws}/assets" "${ws}/scenes" "${ws}/build" "${ws}/captures" "$outside"
    cat >"${ws}/flint.toml" <<'TOML'
[project]
name = "t2_m4_art_mcp_bounds"
entry_scene = "scenes/main.flscn"
TOML
    printf '{"format":"flscn","version":2,"name":"ArtMcpBounds","entities":[]}\n' >"${ws}/scenes/main.flscn"
    ln -s "$outside" "${ws}/escape_link"
    ln -s "${outside}/dangling_shot.png" "${ws}/build/dangling.png"

    local tsv="${TMPD}/art_mcp_results.tsv"

    PYTHONPATH="${MCP_CLIENT_DIR}${PYTHONPATH:+:$PYTHONPATH}" python3 -B - \
        "$studio_bin" "$ws" "$outside" "$tsv" <<'PY'
import json
import os
import sys
from mcp_client import McpStdioClient, MCP_E2E_PROTOCOL

studio_bin, ws, outside, out_tsv = sys.argv[1:5]

CASE_ORDER = [
    "m4_mcp_invalid_art_tool_args_preserve_server",
    "m4_mcp_batch_apply_atomic_rollback_and_undo",
    "m4_mcp_capture_viewport_sandbox_traversal",
    "m4_mcp_capture_viewport_extreme_dims_clamped",
]
results = {}

def record(name: str, ok: bool, reason: str = "") -> None:
    results[name] = (ok, reason)

def assert_no_stub(tool_name: str, msg: str, raw) -> None:
    low = msg.lower()
    if "unknown tool" in low or "not implemented" in low or "unimplemented" in low:
        raise AssertionError(f"{tool_name} stub/unimplemented response: {raw!r}")

def expect_clean_error_or_param_error(client: McpStdioClient, tool_name: str, args: dict) -> dict:
    resp = client.request("tools/call", {"name": tool_name, "arguments": args})
    if "error" in resp:
        err = resp["error"]
        assert_no_stub(tool_name, str(err.get("message", "")), resp)
        if err.get("code") != -32602:
            raise AssertionError(f"{tool_name} unexpected JSON-RPC error: {resp!r}")
        return {"ok": False, "error": err.get("message", "")}
    res = resp.get("result", {})
    if not res.get("isError", False):
        raise AssertionError(f"{tool_name} unexpectedly succeeded on {args!r}: {res!r}")
    sc = res.get("structuredContent")
    if not isinstance(sc, dict) or sc.get("ok") is not False:
        raise AssertionError(f"{tool_name} missing structuredContent.ok=False: {res!r}")
    assert_no_stub(tool_name, str(sc.get("error", "")), res)
    return sc

required_art_tools = [
    "scene.set_mood",
    "render.set_atmosphere",
    "procedural.create_mesh",
    "material.create_procedural",
    "light.spawn",
    "camera.set_view",
    "scene.batch_apply",
    "render.capture_viewport",
]

try:
    with McpStdioClient(
        [studio_bin, "--project", ws, "--mcp-stdio"],
        cwd=ws,
        framing="cl",
        timeout=30.0,
        allow_stderr=False,
    ) as client:
        init_res = client.initialize(protocol_version=MCP_E2E_PROTOCOL)
        if init_res.get("protocolVersion") != MCP_E2E_PROTOCOL:
            raise AssertionError(f"unexpected protocolVersion: {init_res!r}")
        client.notify_initialized()

        tools_by_name = {
            t["name"]: t for t in client.list_tools() if isinstance(t, dict) and "name" in t
        }
        missing = [n for n in required_art_tools if n not in tools_by_name]

        # Case 3: Invalid mood/mesh/material/light/camera args without crash
        if missing:
            record("m4_mcp_invalid_art_tool_args_preserve_server", False, f"missing Art MCP tools (M4 pending): {missing}")
        else:
            try:
                _ = expect_clean_error_or_param_error(client, "scene.set_mood", {"mood": "nonexistent_mood_999"})
                _ = expect_clean_error_or_param_error(client, "scene.set_mood", {"mood": ""})
                _ = expect_clean_error_or_param_error(client, "procedural.create_mesh", {"shape": "unknown_shape_xyz"})
                _ = expect_clean_error_or_param_error(client, "procedural.create_mesh", {"shape": "box", "size": [-1.0, -1.0, -1.0]})
                _ = expect_clean_error_or_param_error(client, "material.create_procedural", {"preset": "unknown_mat_xyz"})
                _ = expect_clean_error_or_param_error(client, "light.spawn", {"kind": "unknown_light_xyz"})
                _ = expect_clean_error_or_param_error(client, "light.spawn", {"kind": "point", "intensity": -5.0, "radius": 0.0})
                _ = expect_clean_error_or_param_error(client, "camera.set_view", {"eye": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 0.0]})
                ping = client.request("ping", {})
                if "error" in ping:
                    raise AssertionError(f"ping failed after invalid Art MCP calls: {ping!r}")
                record("m4_mcp_invalid_art_tool_args_preserve_server", True)
            except Exception as exc:
                record("m4_mcp_invalid_art_tool_args_preserve_server", False, str(exc))

        # Case 4: scene.batch_apply atomic rollback & single EditorTransaction undo
        if missing:
            record("m4_mcp_batch_apply_atomic_rollback_and_undo", False, f"missing Art MCP tools (M4 pending): {missing}")
        else:
            try:
                q_pre = client.call_tool("ecs.query_entities", {})
                pre_count = q_pre.get("count")
                pre_hash = q_pre.get("state_hash")

                # Mid-batch failure must roll back earlier spawn_entity & mood changes
                bad_batch = {
                    "ops": [
                        {"tool": "ecs.spawn_entity", "arguments": {"name": "ShouldRollback1", "position": [1.0, 2.0, 3.0]}},
                        {"tool": "scene.set_mood", "arguments": {"mood": "neon_rain"}},
                        {"tool": "material.assign", "arguments": {"entity_id": 999999, "material_path": "assets/missing.flmat"}},
                        {"tool": "ecs.spawn_entity", "arguments": {"name": "ShouldNeverRun", "position": [4.0, 5.0, 6.0]}},
                    ]
                }
                _ = expect_clean_error_or_param_error(client, "scene.batch_apply", bad_batch)

                q_post = client.call_tool("ecs.query_entities", {})
                if q_post.get("count") != pre_count or q_post.get("state_hash") != pre_hash:
                    raise AssertionError(
                        f"failed scene.batch_apply leaked partial state: before=({pre_count},{pre_hash}), after=({q_post.get('count')},{q_post.get('state_hash')})"
                    )

                # Valid batch commits as single EditorTransaction undoable in 1 step
                ok_batch = {
                    "ops": [
                        {"tool": "ecs.spawn_entity", "arguments": {"name": "BatchA", "position": [0.0, 1.0, 0.0]}},
                        {"tool": "ecs.spawn_entity", "arguments": {"name": "BatchB", "position": [2.0, 1.0, 0.0]}},
                    ]
                }
                _ = client.call_tool("scene.batch_apply", ok_batch)
                q_mid = client.call_tool("ecs.query_entities", {})
                if q_mid.get("count") != pre_count + 2:
                    raise AssertionError(f"valid batch_apply expected +2 entities, got {q_mid!r}")
                _ = client.call_tool("studio.undo_redo", {"action": "undo", "steps": 1})
                q_undone = client.call_tool("ecs.query_entities", {})
                if q_undone.get("count") != pre_count:
                    raise AssertionError(f"1-step undo did not revert entire batch: {q_undone!r}")

                record("m4_mcp_batch_apply_atomic_rollback_and_undo", True)
            except Exception as exc:
                record("m4_mcp_batch_apply_atomic_rollback_and_undo", False, str(exc))

        # Case 6: render.capture_viewport sandbox traversal / symlink / non-.png rejection
        try:
            abs_out = os.path.join(outside, "evil_capture.png")
            for bad_path in [
                "../escape.png",
                "build/../../escape.png",
                abs_out,
                "escape_link/evil.png",
                "build/dangling.png",
                "build/not_a_png.jpg",
                "build/bad\\slash.png",
            ]:
                _ = expect_clean_error_or_param_error(
                    client,
                    "render.capture_viewport",
                    {"output_path": bad_path, "width": 128, "height": 96},
                )
            _ = expect_clean_error_or_param_error(
                client,
                "render.capture_viewport",
                {"output_path": "build/ok_ref_check.png", "reference_path": "../bad_ref.png", "width": 128, "height": 96},
            )
            for leaked in [
                abs_out,
                os.path.join(outside, "evil.png"),
                os.path.join(outside, "dangling_shot.png"),
                os.path.normpath(os.path.join(ws, "../escape.png")),
            ]:
                if os.path.exists(leaked):
                    raise AssertionError(f"sandbox escape created file outside workspace: {leaked}")
            ping = client.request("ping", {})
            if "error" in ping:
                raise AssertionError(f"ping failed after sandbox rejections: {ping!r}")
            record("m4_mcp_capture_viewport_sandbox_traversal", True)
        except Exception as exc:
            record("m4_mcp_capture_viewport_sandbox_traversal", False, str(exc))

        # Case 7: render.capture_viewport extreme dimensions clamped cleanly
        try:
            sc_tiny = client.call_tool(
                "render.capture_viewport",
                {"output_path": "build/cap_tiny.png", "width": 1, "height": 1},
            )
            w_t = sc_tiny.get("width", 0)
            h_t = sc_tiny.get("height", 0)
            if w_t < 64 or h_t < 64:
                raise AssertionError(f"width=1,height=1 not clamped >=64x64: {sc_tiny!r}")
            if not os.path.isfile(os.path.join(ws, "build/cap_tiny.png")):
                raise AssertionError("build/cap_tiny.png missing")

            sc_huge = client.call_tool(
                "render.capture_viewport",
                {"output_path": "build/cap_huge.png", "width": 99999, "height": 99999},
            )
            w_h = sc_huge.get("width", 0)
            h_h = sc_huge.get("height", 0)
            if w_h < 64 or h_h < 64 or w_h > 4096 or h_h > 4096:
                raise AssertionError(f"width=99999,height=99999 not clamped to [64,4096]: {sc_huge!r}")
            if not os.path.isfile(os.path.join(ws, "build/cap_huge.png")):
                raise AssertionError("build/cap_huge.png missing")

            record("m4_mcp_capture_viewport_extreme_dims_clamped", True)
        except Exception as exc:
            record("m4_mcp_capture_viewport_extreme_dims_clamped", False, str(exc))

except Exception as exc:
    for cname in CASE_ORDER:
        if cname not in results:
            record(cname, False, f"MCP stdio session failed: {exc}")

with open(out_tsv, "w", encoding="utf-8") as f:
    for cname in CASE_ORDER:
        ok, reason = results.get(cname, (False, "missing result"))
        clean = reason.replace("\t", " ").replace("\n", " ")
        f.write(f"{cname}\t{'1' if ok else '0'}\t{clean}\n")
PY

    while IFS=$'\t' read -r cname cok creason; do
        [[ -z "$cname" ]] && continue
        if [[ "$cok" == "1" ]]; then
            if [[ "$cname" == "m4_mcp_capture_viewport_extreme_dims_clamped" ]]; then
                if ! validate_png_non_blank "${ws}/build/cap_tiny.png" 64 64 2 >/dev/null 2>&1; then
                    record_case_fail "$cname" "cap_tiny.png failed >=64x64 non-blank PNG check"
                    continue
                fi
                if ! validate_png_non_blank "${ws}/build/cap_huge.png" 64 64 2 >/dev/null 2>&1; then
                    record_case_fail "$cname" "cap_huge.png failed >=64x64 non-blank PNG check"
                    continue
                fi
            fi
            record_case_pass "$cname"
        else
            record_case_fail "$cname" "$creason"
        fi
    done < "$tsv"
}

case_sketch_cli_missing_file_and_bad_args
case_sketch_compile_error_keeps_prior_so_and_recovers
run_art_mcp_stdio_cases
case_mcp_batch_apply_single_approval_gate

print_creative_summary
