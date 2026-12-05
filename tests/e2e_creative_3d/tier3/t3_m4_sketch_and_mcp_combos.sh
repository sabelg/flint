#!/usr/bin/env bash
# PHASES: m1,m2,m3,m4
# Tier 3 Pairwise E2E Suite: HotReload Sketch Loop & Studio Art MCP Batch/Undo Combos (M1-M4)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export ROOT

# shellcheck source=../common/creative_helpers.sh
source "${ROOT}/tests/e2e_creative_3d/common/creative_helpers.sh"

make_isolated_tmp "flint_t3_m4_sketch_mcp"

declare -a CHILD_PIDS=()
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
_stop_child_pid() {
    local pid="$1"
    if [[ -n "$pid" ]] && { kill -0 "$pid" 2>/dev/null || kill -0 -- "-${pid}" 2>/dev/null; }; then
        _kill_descendants "$pid" TERM
        kill -TERM -- "-${pid}" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true
        local i
        for i in 1 2 3 4 5 6 7 8 9 10; do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 0.05
        done
        _kill_descendants "$pid" KILL
        kill -KILL -- "-${pid}" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}
_t3_m4_cleanup() {
    local rc=$?
    local pid
    for pid in "${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"}"; do
        _stop_child_pid "$pid"
    done
    CHILD_PIDS=()
    _e2e_cleanup_tmp || true
    return "$rc"
}
trap _t3_m4_cleanup EXIT
trap '_t3_m4_cleanup; exit 130' INT
trap '_t3_m4_cleanup; exit 143' TERM

if ! resolve_mojo_env; then
    record_case_fail "t3_m4_case1_sketch_hotreload_shapes_tex_mats" "resolve_mojo_env failed"
    record_case_fail "t3_m4_case2_sketch_hotreload_surfaceshader" "resolve_mojo_env failed"
    record_case_fail "t3_m4_case3_art_mcp_batch_apply_and_capture" "resolve_mojo_env failed"
    record_case_fail "t3_m4_case4_art_mcp_undo_reverts_batch_and_viewport" "resolve_mojo_env failed"
    print_creative_summary
fi

# ---------------------------------------------------------------------------
# Helper: inspect M4 sketch hot-reload prerequisites on disk
# ---------------------------------------------------------------------------
_missing_sketch_prereqs() {
    local mode="$1"
    local -a missing=()
    if ! grep -qE '^[[:space:]]*sketch\)' "${ROOT}/tools/flint.sh"; then
        missing+=("tools/flint.sh sketch subcommand")
    fi
    if [[ ! -f "${ROOT}/examples/sketch_host/main.mojo" ]]; then
        missing+=("examples/sketch_host/main.mojo")
    fi
    if [[ ! -f "${ROOT}/src/flint/sketch/host.mojo" ]]; then
        missing+=("src/flint/sketch/host.mojo")
    fi
    if [[ "$mode" == "shapes_tex" ]]; then
        [[ -f "${ROOT}/src/flint/procedural/shapes.mojo" ]] || missing+=("src/flint/procedural/shapes.mojo")
        [[ -f "${ROOT}/src/flint/procedural/textures.mojo" ]] || missing+=("src/flint/procedural/textures.mojo")
    elif [[ "$mode" == "surface_shader" ]]; then
        [[ -f "${ROOT}/src/flint/procedural/shapes.mojo" ]] || missing+=("src/flint/procedural/shapes.mojo")
        [[ -f "${ROOT}/src/flint/procedural/textures.mojo" ]] || missing+=("src/flint/procedural/textures.mojo")
        [[ -f "${ROOT}/src/flint/render/surface_shader.mojo" ]] || missing+=("src/flint/render/surface_shader.mojo")
    fi
    if [[ "${#missing[@]}" -gt 0 ]]; then
        local IFS=", "
        echo "${missing[*]}"
        return 1
    fi
    return 0
}

_wait_for_sketch_marker() {
    local pid="$1"
    local marker_png="$2"
    local state_log="$3"
    local ver="$4"
    local deadline_s="${5:-30}"
    local end_sec=$((SECONDS + deadline_s))
    while true; do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 2
        fi
        if [[ -s "$marker_png" ]] && grep -q "^ver=${ver}|" "$state_log" 2>/dev/null; then
            return 0
        fi
        if (( SECONDS >= end_sec )); then
            return 1
        fi
        sleep 0.05
    done
}

# ---------------------------------------------------------------------------
# Case 1: Persistent flint.sh sketch + HotReloadHost reloading shapes +
#         TexCanvas + mat_* while preserving camera pose & TweakPanel state
# ---------------------------------------------------------------------------
test_case_1_sketch_hotreload_shapes_tex_mats() {
    local case_name="t3_m4_case1_sketch_hotreload_shapes_tex_mats"
    local missing=""
    if ! missing="$(_missing_sketch_prereqs "shapes_tex")"; then
        record_case_fail "$case_name" "contract-pending: missing ${missing}"
        return
    fi

    if ! resolve_sketch_host_bin; then
        record_case_fail "$case_name" "failed to resolve/build flint-sketch-host"
        return
    fi

    local sketch_help_out="" sketch_help_rc=0
    sketch_help_out="$(timeout -k 5 30 bash "${ROOT}/tools/flint.sh" sketch --help 2>&1)" || sketch_help_rc=$?
    if grep -qE "Unknown command|Flint Engine v5 CLI|Usage: bash tools/flint\.sh <command>" <<<"$sketch_help_out" \
        || [[ -z "$sketch_help_out" && "$sketch_help_rc" -ne 0 ]]; then
        record_case_fail "$case_name" "contract-pending: tools/flint.sh sketch subcommand not implemented"
        return
    fi

    local ws="${TMPD}/case1_sketch"
    local state_dir="${TMPD}/state_case1"
    local xdg_dir="${TMPD}/xdg_case1"
    mkdir -p "$ws" "$state_dir" "$xdg_dir"

    local art_file="${ws}/art_combo.mojo"
    local shot_pre="${ws}/shot_pre.png"
    local shot_post="${ws}/shot_post.png"
    local state_log="${ws}/reload_state.log"
    local host_log="${ws}/sketch_host.log"

    # Pre-seed tweaks.cfg so v1 tweak_load() picks up non-default roughness (0.85),
    # then v1 _on_frame mutates camera + tweak_set(0.75) before v2 reloads.
    cat >"${ws}/tweaks.cfg" <<'CFG'
mat.roughness = 0.85
CFG

    _write_case1_sketch() {
        local ver="$1"
        local tmp_src="${ws}/art_combo.mojo.tmp.$$"
        if [[ "$ver" == "1" ]]; then
            cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.core.math import Vec3
from flint.procedural.shapes import box, grid
from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr
from flint.sketch import Stage3D

def _append_log(line: String):
    var cmd = "printf '%s\\n' '" + line + "' >> '${state_log}'"
    _ = external_call["system", Int32](cmd.as_c_string_span())

def _on_frame(mut stage: Stage3D, _dt: Float32):
    if stage.tweak_get_int("captured_v1") == 0:
        _ = stage.tweak_set("captured_v1", Float32(1))
        _ = stage.capture_shot("${shot_pre}")
        # Mutate both camera pose and TweakPanel override after pre-shot; v2 must preserve both.
        stage.set_camera(Vec3(4.1, 2.7, 5.1), Vec3(0.0, 0.3, 0.0), Float32(55.0))
        _ = stage.tweak_set("mat.roughness", Float32(0.75))
        var pid = Int(external_call["getpid", Int32]())
        var eye = stage.camera_eye()
        var rgh = stage.tweak_get("mat.roughness")
        _append_log(
            "ver=1|pid="
            + String(pid)
            + "|eye="
            + String(eye.x)
            + ","
            + String(eye.y)
            + ","
            + String(eye.z)
            + "|roughness="
            + String(rgh)
        )

def main():
    var stage = Stage3D("T3 Case1 Sketch", width=320, height=180, mood="golden_hour", headless=True)
    var c = TexCanvas(64, 64)
    c.checker(8)
    var slot = c.upload(stage)
    _ = stage.tweak_number("mat.roughness", Float32(0.25), Float32(0.05), Float32(0.95), Float32(0.05))
    _ = stage.tweak_int("captured_v1", 0, 0, 1)
    _ = stage.tweak_load()
    var rgh = stage.tweak_get("mat.roughness")
    _ = stage.add(grid(8.0, 8.0, 8, 8, True), mat_clay(Vec3(0.35, 0.35, 0.38)), pos=Vec3(0.0, -0.6, 0.0))
    _ = stage.add(box(1.0, 1.0, 1.0, 0.04, False), mat_pbr(Vec3(0.85, 0.35, 0.22), rgh, Float32(0.2), albedo_tex=slot), pos=Vec3(0.0, 0.4, 0.0))
    stage.set_camera(Vec3(3.2, 2.2, 4.2), Vec3(0.0, 0.3, 0.0), Float32(55.0))
    stage.on_frame(_on_frame)
    stage.run()
MOJO
        else
            # Keep mood fixed ("golden_hour") so geometry+texture+material reload is isolated.
            # Do NOT call stage.set_camera(...) or stage.tweak_load() or reset mat.roughness in v2.
            cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.core.math import Vec3
from flint.procedural.shapes import grid, torus
from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr
from flint.sketch import Stage3D

def _append_log(line: String):
    var cmd = "printf '%s\\n' '" + line + "' >> '${state_log}'"
    _ = external_call["system", Int32](cmd.as_c_string_span())

def _on_frame(mut stage: Stage3D, _dt: Float32):
    if stage.tweak_get_int("captured_v2") == 0:
        _ = stage.tweak_set("captured_v2", Float32(1))
        _ = stage.capture_shot("${shot_post}")
        var pid = Int(external_call["getpid", Int32]())
        var eye = stage.camera_eye()
        var rgh = stage.tweak_get("mat.roughness")
        _append_log(
            "ver=2|pid="
            + String(pid)
            + "|eye="
            + String(eye.x)
            + ","
            + String(eye.y)
            + ","
            + String(eye.z)
            + "|roughness="
            + String(rgh)
        )

def main():
    var stage = Stage3D("T3 Case1 Sketch", width=320, height=180, mood="golden_hour", headless=True)
    var c = TexCanvas(64, 64)
    c.wood_grain(Float32(6.0), Float32(0.35), 42)
    var slot = c.upload(stage)
    _ = stage.tweak_number("mat.roughness", Float32(0.25), Float32(0.05), Float32(0.95), Float32(0.05))
    _ = stage.tweak_int("captured_v2", 0, 0, 1)
    var rgh = stage.tweak_get("mat.roughness")
    _ = stage.add(grid(8.0, 8.0, 8, 8, True), mat_clay(Vec3(0.35, 0.35, 0.38)), pos=Vec3(0.0, -0.6, 0.0))
    _ = stage.add(torus(0.75, 0.25, 24, 14, True), mat_pbr(Vec3(0.18, 0.62, 0.88), rgh, Float32(0.55), albedo_tex=slot), pos=Vec3(0.0, 0.5, 0.0))
    stage.on_frame(_on_frame)
    stage.run()
MOJO
        fi
        mv -f "$tmp_src" "$art_file"
    }

    _write_case1_sketch 1

    local -a sketch_args=("$art_file")
    if grep -q -- "--headless" <<<"$sketch_help_out"; then
        sketch_args+=("--headless")
    fi

    set -m
    (
        cd "$ws" || exit 1
        export FLINT_STATE_DIR="$state_dir"
        export XDG_STATE_HOME="$xdg_dir"
        export FLINT_HEADLESS=1
        exec bash "${ROOT}/tools/flint.sh" sketch "${sketch_args[@]}" >"$host_log" 2>&1
    ) &
    local sketch_pid=$!
    set +m
    CHILD_PIDS+=("$sketch_pid")

    if ! _wait_for_sketch_marker "$sketch_pid" "$shot_pre" "$state_log" 1 30; then
        _stop_child_pid "$sketch_pid"
        record_case_fail "$case_name" "persistent flint.sh sketch v1 failed to initialize (log: $(tail -n 8 "$host_log" 2>/dev/null | tr '\n' ' '))"
        return
    fi

    # Overwrite sketch in-place while the persistent host process remains running
    _write_case1_sketch 2
    if ! _wait_for_sketch_marker "$sketch_pid" "$shot_post" "$state_log" 2 25; then
        _stop_child_pid "$sketch_pid"
        record_case_fail "$case_name" "persistent flint.sh sketch failed live hot-reload to v2 (log: $(tail -n 8 "$host_log" 2>/dev/null | tr '\n' ' '))"
        return
    fi

    if ! kill -0 "$sketch_pid" 2>/dev/null; then
        _stop_child_pid "$sketch_pid"
        record_case_fail "$case_name" "persistent sketch host exited unexpectedly around reload"
        return
    fi
    _stop_child_pid "$sketch_pid"

    local state_err=""
    if ! state_err="$(python3 -B - "$state_log" <<'PY' 2>&1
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
    raise SystemExit(f"host PID changed across reload: {by_ver[1]['pid']} vs {by_ver[2]['pid']}")

e1 = [float(x) for x in by_ver[1]["eye"].split(",")]
e2 = [float(x) for x in by_ver[2]["eye"].split(",")]
for i, exp in enumerate((4.1, 2.7, 5.1)):
    if abs(e1[i] - exp) > 0.05:
        raise SystemExit(f"v1 mutated camera eye unexpected: {e1} vs expected ~{exp}")
    if abs(e2[i] - e1[i]) > 0.05:
        raise SystemExit(f"camera eye drifted across hot-reload: {e1} vs {e2}")

r1 = float(by_ver[1]["roughness"])
r2 = float(by_ver[2]["roughness"])
if abs(r1 - 0.75) > 0.02 or abs(r2 - 0.75) > 0.02:
    raise SystemExit(f"TweakPanel roughness override not preserved: v1={r1}, v2={r2}, expected 0.75")
PY
    )"; then
        record_case_fail "$case_name" "$state_err"
        return
    fi

    if ! validate_png_non_blank "$shot_pre" 160 90 8 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "$case_name" "pre-reload PNG invalid or blank: $shot_pre"
        return
    fi
    if ! validate_png_non_blank "$shot_post" 160 90 8 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "$case_name" "post-reload PNG invalid or blank: $shot_post"
        return
    fi
    if ! validate_png_diff "$shot_pre" "$shot_post" 0.01 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "$case_name" "hot-reload did not update rendered PNG output"
        return
    fi

    # Also verify HotReloadHost.reload_generation increments (1 -> 2) on the same host process
    # while preserving camera pose and TweakPanel override across shapes+TexCanvas+mat_* reload.
    local hr_dir="${ws}/hr_gen_probe"
    local hr_src="${hr_dir}/hr_gen_probe.mojo"
    local hr_bin="${TMPD}/bin_case1_hr_probe"
    local hr_log="${hr_dir}/compile.log"
    mkdir -p "$hr_dir"
    cat >"$hr_src" <<'MOJO'
from std.ffi import external_call
from std.math import abs
from flint.app.hot_reload import HotReloadHost
from flint.core.math import Vec3
from flint.platform.os import env_value, write_bytes
from flint.procedural.shapes import box, grid
from flint.procedural.textures import TexCanvas, mat_clay, mat_pbr
from flint.sketch import Stage3D

comptime HR_RES_ID: UInt64 = UInt64(0xE4E2673D00000001)


def _write_text(path: String, text: String) -> Bool:
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_bytes(path, buf)


def _guest_code(is_v2: Bool) -> String:
    var s = String("from flint.app import FLINT_PLUGIN_API_VERSION, FlintPluginApiV2\n")
    s += "from flint.core.math import Vec3\n"
    s += "from flint.procedural.shapes import box, torus\n"
    s += "from flint.procedural.textures import TexCanvas, mat_pbr\n\n"
    s += "comptime HR_RES_ID: UInt64 = UInt64(0xE4E2673D00000001)\n\n"
    s += "def build_scene(rgh: Float32) -> Int32:\n"
    s += "    var c = TexCanvas(64, 64)\n"
    if not is_v2:
        s += "    c.checker(8)\n"
        s += "    var mesh = box(1.0, 1.0, 1.0, 0.04, False)\n"
        s += "    var mat = mat_pbr(Vec3(0.85, 0.35, 0.22), rgh, Float32(0.2))\n"
        s += "    _ = c.width\n"
        s += "    _ = mat.kind\n"
        s += "    return Int32(mesh.vertex_count())\n\n"
    else:
        s += "    c.wood_grain(Float32(6.0), Float32(0.35), 42)\n"
        s += "    var mesh = torus(0.75, 0.25, 24, 14, True)\n"
        s += "    var mat = mat_pbr(Vec3(0.18, 0.62, 0.88), rgh, Float32(0.55))\n"
        s += "    _ = c.width\n"
        s += "    _ = mat.kind\n"
        s += "    return Int32(mesh.vertex_count())\n\n"
    s += "@export(\"flint_plugin_api_version\")\n"
    s += "def flint_plugin_api_version() abi(\"C\") -> UInt32:\n"
    s += "    return FLINT_PLUGIN_API_VERSION\n\n"
    s += "@export(\"flint_plugin_on_load\")\n"
    s += "def flint_plugin_on_load(api_ptr: Int, _world_ptr: Int, res_ptr: Int, is_reload: Int32) abi(\"C\") -> Int32:\n"
    s += "    if api_ptr == 0:\n"
    s += "        return -2\n"
    s += "    var api = Pointer[FlintPluginApiV2, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]\n"
    s += "    if not api.is_valid():\n"
    s += "        return -2\n"
    if not is_v2:
        s += "    var verts = build_scene(Float32(0.25))\n"
    else:
        s += "    var verts = build_scene(Float32(0.75))\n"
    s += "    if verts <= 0:\n"
    s += "        return -3\n"
    s += "    if is_reload == 0:\n"
    s += "        var init_val = List[Int64](length=1, fill=Int64(verts))\n"
    s += "        var mem = api.upsert_pod_resource(res_ptr, HR_RES_ID, 8, Int(init_val.unsafe_ptr()))\n"
    s += "        _ = len(init_val)\n"
    s += "        if mem == 0:\n"
    s += "            return -4\n"
    s += "    else:\n"
    s += "        var rptr = api.get_resource_ptr(res_ptr, HR_RES_ID)\n"
    s += "        if rptr == 0:\n"
    s += "            return -5\n"
    s += "        Pointer[Int64, MutAnyOrigin](unsafe_from_address=rptr)[unsafe_offset=0] += Int64(100)\n"
    s += "    return 0\n\n"
    s += "@export(\"flint_plugin_on_step\")\n"
    s += "def flint_plugin_on_step(api_ptr: Int, _world_ptr: Int, res_ptr: Int, _dt: Float32) abi(\"C\") -> Int32:\n"
    s += "    if api_ptr == 0:\n"
    s += "        return -2\n"
    s += "    var api = Pointer[FlintPluginApiV2, ImmutAnyOrigin](unsafe_from_address=api_ptr)[unsafe_offset=0]\n"
    s += "    if not api.is_valid():\n"
    s += "        return -2\n"
    s += "    var rptr = api.get_resource_ptr(res_ptr, HR_RES_ID)\n"
    s += "    if rptr == 0:\n"
    s += "        return -5\n"
    if not is_v2:
        s += "    Pointer[Int64, MutAnyOrigin](unsafe_from_address=rptr)[unsafe_offset=0] += Int64(1)\n"
        s += "    return 1\n\n"
    else:
        s += "    Pointer[Int64, MutAnyOrigin](unsafe_from_address=rptr)[unsafe_offset=0] += Int64(2)\n"
        s += "    return 2\n\n"
    s += "@export(\"flint_plugin_on_unload\")\n"
    s += "def flint_plugin_on_unload(_api_ptr: Int, _world_ptr: Int, _res_ptr: Int, _is_reload: Int32) abi(\"C\") -> None:\n"
    s += "    pass\n"
    return s^


def main() raises:
    var tmpd = env_value("HR_TMPD")
    var mojo_bin = env_value("HR_MOJO")
    var root = env_value("HR_ROOT")
    var g1_src = tmpd + "/g1.mojo"
    var g2_src = tmpd + "/g2.mojo"
    var g1_so = tmpd + "/g1.so"
    var g2_so = tmpd + "/g2.so"
    if not _write_text(g1_src, _guest_code(False)) or not _write_text(g2_src, _guest_code(True)):
        raise Error("failed writing HotReloadHost probe sources")
    var cmd1 = mojo_bin + " build -I " + root + "/src " + g1_src + " --emit shared-lib -o " + g1_so + " -O0 --Werror"
    var cmd2 = mojo_bin + " build -I " + root + "/src " + g2_src + " --emit shared-lib -o " + g2_so + " -O0 --Werror"
    if external_call["system", Int32](cmd1.as_c_string_span()) != 0:
        raise Error("g1 shared-lib build failed")
    if external_call["system", Int32](cmd2.as_c_string_span()) != 0:
        raise Error("g2 shared-lib build failed")

    var stage = Stage3D("T3 HR Gen", width=240, height=135, mood="golden_hour", headless=True)
    try:
        _ = stage.tweak_number("mat.roughness", Float32(0.25), Float32(0.05), Float32(0.95), Float32(0.05))
        var c_host = TexCanvas(64, 64)
        c_host.checker(8)
        var slot_host = c_host.upload(stage)
        _ = stage.add(grid(6.0, 6.0, 6, 6, True), mat_clay(Vec3(0.35, 0.35, 0.38)), pos=Vec3(0.0, -0.6, 0.0))
        _ = stage.add(
            box(1.0, 1.0, 1.0, 0.04, False),
            mat_pbr(Vec3(0.85, 0.35, 0.22), stage.tweak_get("mat.roughness"), Float32(0.2), albedo_tex=slot_host),
        )
        var host = HotReloadHost(tmpd + "/hr_stage")
        var host_pid_0 = Int(external_call["getpid", Int32]())

        if not host.load_or_reload(g1_so, stage.app.world, stage.app.resources):
            raise Error("HotReloadHost v1 load failed: " + host.last_error)
        if host.reload_generation != 1:
            raise Error("expected reload_generation == 1 after v1 load")
        if host.step(stage.app.world, stage.app.resources, Float32(1.0 / 60.0)) != 1:
            raise Error("expected v1 host.step == 1")
        var rptr1 = stage.app.resources.get_raw_ptr(HR_RES_ID)
        if rptr1 == 0 or Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=rptr1)[unsafe_offset=0] <= 1:
            raise Error("v1 POD resource missing or unpopulated")

        var custom_eye = Vec3(4.1, 2.7, 5.1)
        stage.set_camera(custom_eye, Vec3(0.0, 0.3, 0.0), fov_deg=55.0)
        if not stage.tweak_set("mat.roughness", Float32(0.75)):
            raise Error("tweak_set mat.roughness failed")

        if not host.load_or_reload(g2_so, stage.app.world, stage.app.resources):
            raise Error("HotReloadHost v2 reload failed: " + host.last_error)
        if host.reload_generation != 2:
            raise Error("expected reload_generation == 2 after v2 reload")
        if host.step(stage.app.world, stage.app.resources, Float32(1.0 / 60.0)) != 2:
            raise Error("expected v2 host.step == 2")
        var rptr2 = stage.app.resources.get_raw_ptr(HR_RES_ID)
        if rptr2 == 0 or Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=rptr2)[unsafe_offset=0] <= 102:
            raise Error("v2 POD resource did not preserve v1 state + reload/step increments")

        var host_pid_1 = Int(external_call["getpid", Int32]())
        if host_pid_0 != host_pid_1:
            raise Error("host PID mismatch")

        var got_eye = stage.camera_eye()
        if abs(got_eye.x - custom_eye.x) > Float32(0.05) or abs(got_eye.y - custom_eye.y) > Float32(0.05) or abs(got_eye.z - custom_eye.z) > Float32(0.05):
            raise Error("camera eye not preserved across HotReloadHost reload")
        if abs(stage.tweak_get("mat.roughness") - Float32(0.75)) > Float32(0.02):
            raise Error("TweakPanel roughness not preserved across HotReloadHost reload")
        if not host.unload(stage.app.world, stage.app.resources):
            raise Error("HotReloadHost unload failed: " + host.last_error)
    finally:
        stage.app.shutdown()
MOJO

    if ! timeout -k 5 180 "$MOJO_BIN" build -I "${ROOT}/src" "${E2E_MOJO_OPT:--O3}" --fp-mode contract=off --Werror "$hr_src" -o "$hr_bin" >"$hr_log" 2>&1; then
        record_case_fail "$case_name" "HotReloadHost reload_generation probe compile failed: $(tail -n 6 "$hr_log" | tr '\n' ' ')"
        return
    fi
    local hr_out="" hr_rc=0
    hr_out="$(HR_TMPD="$hr_dir" HR_MOJO="$MOJO_BIN" HR_ROOT="$ROOT" timeout -k 5 120 "$hr_bin" 2>&1)" || hr_rc=$?
    if [[ "$hr_rc" -ne 0 ]]; then
        record_case_fail "$case_name" "HotReloadHost reload_generation probe failed (rc=${hr_rc}): ${hr_out}"
        return
    fi

    record_case_pass "$case_name"
}

# ---------------------------------------------------------------------------
# Case 2: Persistent flint.sh sketch hot-reloading unified M5 SurfaceShader
#         sketch while preserving camera pose & TweakPanel overrides
# ---------------------------------------------------------------------------
test_case_2_sketch_hotreload_surfaceshader() {
    local case_name="t3_m4_case2_sketch_hotreload_surfaceshader"
    local missing=""
    if ! missing="$(_missing_sketch_prereqs "surface_shader")"; then
        record_case_fail "$case_name" "contract-pending: missing ${missing}"
        return
    fi

    if ! resolve_sketch_host_bin; then
        record_case_fail "$case_name" "failed to resolve/build flint-sketch-host"
        return
    fi

    local sketch_help_out="" sketch_help_rc=0
    sketch_help_out="$(timeout -k 5 30 bash "${ROOT}/tools/flint.sh" sketch --help 2>&1)" || sketch_help_rc=$?
    if grep -qE "Unknown command|Flint Engine v5 CLI|Usage: bash tools/flint\.sh <command>" <<<"$sketch_help_out" \
        || [[ -z "$sketch_help_out" && "$sketch_help_rc" -ne 0 ]]; then
        record_case_fail "$case_name" "contract-pending: tools/flint.sh sketch subcommand not implemented"
        return
    fi

    local ws="${TMPD}/case2_shader_sketch"
    local state_dir="${TMPD}/state_case2"
    local xdg_dir="${TMPD}/xdg_case2"
    mkdir -p "$ws" "$state_dir" "$xdg_dir"

    local art_file="${ws}/art_shader.mojo"
    local shot_pre="${ws}/shader_pre.png"
    local shot_post="${ws}/shader_post.png"
    local state_log="${ws}/reload_state.log"
    local host_log="${ws}/sketch_host.log"

    cat >"${ws}/tweaks.cfg" <<'CFG'
shader.speed = 2.50
CFG

    _write_case2_sketch() {
        local ver="$1"
        local tmp_src="${ws}/art_shader.mojo.tmp.$$"
        if [[ "$ver" == "1" ]]; then
            cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.core.math import Vec3
from flint.procedural.shapes import grid, sphere
from flint.procedural.textures import mat_clay
from flint.render.shader_dsl import ShaderDsl, cosine_palette, noise3d
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch import Stage3D, StageMaterial

def _append_log(line: String):
    var cmd = "printf '%s\\n' '" + line + "' >> '${state_log}'"
    _ = external_call["system", Int32](cmd.as_c_string_span())

def _eval_art_v1(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var n = noise3d(inp.world_pos * Float32(1.5) + dsl.vec3(inp.time * Float32(0.2), dsl.f32(0.0), dsl.f32(0.0)))
    var col = cosine_palette(
        n,
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.25), metallic=dsl.f32(0.1))

def _on_frame(mut stage: Stage3D, _dt: Float32):
    if stage.tweak_get_int("captured_v1") == 0:
        _ = stage.tweak_set("captured_v1", Float32(1))
        _ = stage.capture_shot("${shot_pre}")
        stage.set_camera(Vec3(3.9, 2.4, 4.9), Vec3(0.0, 0.3, 0.0), Float32(55.0))
        _ = stage.tweak_set("shader.speed", Float32(3.25))
        var pid = Int(external_call["getpid", Int32]())
        var eye = stage.camera_eye()
        var spd = stage.tweak_get("shader.speed")
        _append_log(
            "ver=1|pid="
            + String(pid)
            + "|eye="
            + String(eye.x)
            + ","
            + String(eye.y)
            + ","
            + String(eye.z)
            + "|speed="
            + String(spd)
        )

def main():
    var stage = Stage3D("T3 Case2 Shader Sketch", width=320, height=180, mood="void_gallery", headless=True)
    var sh = SurfaceShader("live_art", _eval_art_v1)
    _ = stage.tweak_number("shader.speed", Float32(1.0), Float32(0.1), Float32(5.0), Float32(0.05))
    _ = stage.tweak_int("captured_v1", 0, 0, 1)
    _ = stage.tweak_load()
    _ = stage.add(grid(8.0, 8.0, 8, 8, True), mat_clay(Vec3(0.3, 0.3, 0.34)), pos=Vec3(0.0, -0.6, 0.0))
    _ = stage.add(sphere(0.9, 24, True), StageMaterial.surface_shader(sh), pos=Vec3(0.0, 0.4, 0.0))
    stage.set_camera(Vec3(2.8, 1.8, 3.8), Vec3(0.0, 0.3, 0.0), Float32(55.0))
    stage.on_frame(_on_frame)
    stage.run()
MOJO
        else
            # Keep mood fixed ("void_gallery") and do NOT reset camera or shader.speed in v2.
            cat >"$tmp_src" <<MOJO
from std.ffi import external_call
from flint.core.math import Vec3
from flint.procedural.shapes import grid, sphere
from flint.procedural.textures import mat_clay
from flint.render.shader_dsl import ShaderDsl, fbm, fresnel, smoothstep
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch import Stage3D, StageMaterial

def _append_log(line: String):
    var cmd = "printf '%s\\n' '" + line + "' >> '${state_log}'"
    _ = external_call["system", Int32](cmd.as_c_string_span())

def _eval_art_v2(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var f = fresnel(inp.normal, inp.view_dir, power=2.5)
    var n = fbm(inp.local_pos * Float32(3.0), octaves=3)
    var band = smoothstep(dsl.f32(-0.3), dsl.f32(0.6), n)
    var col = dsl.vec3_const(0.95, 0.22, 0.14) * f + dsl.vec3_const(0.15, 0.88, 0.92) * band
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.15),
        metallic=dsl.f32(0.7),
        emissive=col * Float32(1.6),
    )

def _on_frame(mut stage: Stage3D, _dt: Float32):
    if stage.tweak_get_int("captured_v2") == 0:
        _ = stage.tweak_set("captured_v2", Float32(1))
        _ = stage.capture_shot("${shot_post}")
        var pid = Int(external_call["getpid", Int32]())
        var eye = stage.camera_eye()
        var spd = stage.tweak_get("shader.speed")
        _append_log(
            "ver=2|pid="
            + String(pid)
            + "|eye="
            + String(eye.x)
            + ","
            + String(eye.y)
            + ","
            + String(eye.z)
            + "|speed="
            + String(spd)
        )

def main():
    var stage = Stage3D("T3 Case2 Shader Sketch", width=320, height=180, mood="void_gallery", headless=True)
    var sh = SurfaceShader("live_art", _eval_art_v2)
    _ = stage.tweak_number("shader.speed", Float32(1.0), Float32(0.1), Float32(5.0), Float32(0.05))
    _ = stage.tweak_int("captured_v2", 0, 0, 1)
    _ = stage.add(grid(8.0, 8.0, 8, 8, True), mat_clay(Vec3(0.3, 0.3, 0.34)), pos=Vec3(0.0, -0.6, 0.0))
    _ = stage.add(sphere(0.9, 24, True), StageMaterial.surface_shader(sh), pos=Vec3(0.0, 0.4, 0.0))
    stage.on_frame(_on_frame)
    stage.run()
MOJO
        fi
        mv -f "$tmp_src" "$art_file"
    }

    _write_case2_sketch 1

    local -a sketch_args=("$art_file")
    if grep -q -- "--headless" <<<"$sketch_help_out"; then
        sketch_args+=("--headless")
    fi

    set -m
    (
        cd "$ws" || exit 1
        export FLINT_STATE_DIR="$state_dir"
        export XDG_STATE_HOME="$xdg_dir"
        export FLINT_HEADLESS=1
        exec bash "${ROOT}/tools/flint.sh" sketch "${sketch_args[@]}" >"$host_log" 2>&1
    ) &
    local sketch_pid=$!
    set +m
    CHILD_PIDS+=("$sketch_pid")

    if ! _wait_for_sketch_marker "$sketch_pid" "$shot_pre" "$state_log" 1 30; then
        _stop_child_pid "$sketch_pid"
        record_case_fail "$case_name" "initial SurfaceShader sketch failed (log: $(tail -n 8 "$host_log" 2>/dev/null | tr '\n' ' '))"
        return
    fi

    _write_case2_sketch 2
    if ! _wait_for_sketch_marker "$sketch_pid" "$shot_post" "$state_log" 2 25; then
        _stop_child_pid "$sketch_pid"
        record_case_fail "$case_name" "reloaded SurfaceShader sketch failed (log: $(tail -n 8 "$host_log" 2>/dev/null | tr '\n' ' '))"
        return
    fi

    if ! kill -0 "$sketch_pid" 2>/dev/null; then
        _stop_child_pid "$sketch_pid"
        record_case_fail "$case_name" "persistent sketch host exited unexpectedly on SurfaceShader reload"
        return
    fi
    _stop_child_pid "$sketch_pid"

    local state_err=""
    if ! state_err="$(python3 -B - "$state_log" <<'PY' 2>&1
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
    raise SystemExit(f"host PID changed across SurfaceShader reload: {by_ver[1]['pid']} vs {by_ver[2]['pid']}")

e1 = [float(x) for x in by_ver[1]["eye"].split(",")]
e2 = [float(x) for x in by_ver[2]["eye"].split(",")]
for i, exp in enumerate((3.9, 2.4, 4.9)):
    if abs(e1[i] - exp) > 0.05:
        raise SystemExit(f"v1 mutated camera eye unexpected: {e1} vs expected ~{exp}")
    if abs(e2[i] - e1[i]) > 0.05:
        raise SystemExit(f"camera eye drifted across SurfaceShader reload: {e1} vs {e2}")

s1 = float(by_ver[1]["speed"])
s2 = float(by_ver[2]["speed"])
if abs(s1 - 3.25) > 0.02 or abs(s2 - 3.25) > 0.02:
    raise SystemExit(f"TweakPanel shader.speed override not preserved: v1={s1}, v2={s2}, expected 3.25")
PY
    )"; then
        record_case_fail "$case_name" "$state_err"
        return
    fi

    if ! validate_png_non_blank "$shot_pre" 160 90 8 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "$case_name" "pre-reload shader PNG invalid or blank"
        return
    fi
    if ! validate_png_non_blank "$shot_post" 160 90 8 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "$case_name" "post-reload shader PNG invalid or blank"
        return
    fi
    if ! validate_png_diff "$shot_pre" "$shot_post" 0.01 --ignore-alpha >/dev/null 2>&1; then
        record_case_fail "$case_name" "shader hot-reload did not update rendered PNG output"
        return
    fi
    record_case_pass "$case_name"
}

# ---------------------------------------------------------------------------
# Cases 3 & 4: Studio Art MCP scene.batch_apply + capture_viewport + undo_redo
# ---------------------------------------------------------------------------
test_case_3_and_4_studio_art_mcp_batch_and_undo() {
    local case3="t3_m4_case3_art_mcp_batch_apply_and_capture"
    local case4="t3_m4_case4_art_mcp_undo_reverts_batch_and_viewport"

    if ! resolve_bin "flint-studio" "studio"; then
        record_case_fail "$case3" "resolve_bin flint-studio failed"
        record_case_fail "$case4" "resolve_bin flint-studio failed"
        return
    fi
    local studio_bin="$RESOLVED_BIN"

    local proj_dir="${TMPD}/mcp_art_proj"
    local state_dir="${TMPD}/state_mcp"
    local xdg_dir="${TMPD}/xdg_mcp"
    mkdir -p "${proj_dir}/assets" "${proj_dir}/scenes" "${proj_dir}/captures" "$state_dir" "$xdg_dir"

    cat >"${proj_dir}/flint.toml" <<'TOML'
[project]
name = "t3_m4_art_mcp"
entry_scene = "scenes/main.flscn"
TOML

    printf '{"format":"flscn","version":2,"name":"T3M4ArtMcpMain","entities":[]}\n' >"${proj_dir}/scenes/main.flscn"

    local py_log="${TMPD}/mcp_art_batch.log"
    local py_rc=0
    FLINT_STATE_DIR="$state_dir" \
    XDG_STATE_HOME="$xdg_dir" \
    PYTHONPATH="${MCP_CLIENT_DIR}" \
    python3 -B - "$studio_bin" "$proj_dir" >"$py_log" 2>&1 <<'PY' || py_rc=$?
import os
import sys
from mcp_client import MCP_E2E_PROTOCOL, McpStdioClient

studio_bin, proj_dir = sys.argv[1], sys.argv[2]

REQUIRED_ART_TOOLS = (
    "scene.set_mood",
    "render.set_atmosphere",
    "procedural.create_mesh",
    "material.create_procedural",
    "light.spawn",
    "camera.set_view",
    "scene.batch_apply",
)
REQUIRED_BASELINE = (
    "ecs.query_entities",
    "render.capture_viewport",
    "studio.undo_redo",
)

def pick_prop(schema: dict, candidates: tuple[str, ...], default: str) -> str:
    props = (schema or {}).get("properties") or {}
    for c in candidates:
        if c in props:
            return c
    return default

with McpStdioClient(
    [studio_bin, "--project", proj_dir, "--mcp-stdio"],
    cwd=proj_dir,
    framing="cl",
    timeout=60.0,
    allow_stderr=False,
) as client:
    init_res = client.initialize(protocol_version=MCP_E2E_PROTOCOL)
    assert init_res.get("protocolVersion") == MCP_E2E_PROTOCOL, f"unexpected protocolVersion: {init_res!r}"
    client.notify_initialized()

    tools = client.list_tools()
    tool_map = {t.get("name"): t for t in tools if isinstance(t, dict)}

    missing_base = [name for name in REQUIRED_BASELINE if name not in tool_map]
    if missing_base:
        print(f"MISSING_BASELINE: {', '.join(missing_base)}")
        sys.exit(2)

    missing_art = [name for name in REQUIRED_ART_TOOLS if name not in tool_map]
    if missing_art:
        print(f"CONTRACT_PENDING: missing Art MCP v2 tool(s): {', '.join(missing_art)}")
        sys.exit(3)

    # Baseline query + viewport capture
    q0 = client.call_tool("ecs.query_entities", {})
    h0 = q0["state_hash"]
    count0 = int(q0["count"])

    cap_before = client.call_tool("render.capture_viewport", {
        "output_path": "captures/before_batch.png",
        "width": 320,
        "height": 180,
    })
    assert cap_before.get("width") == 320 and cap_before.get("height") == 180, f"bad before capture: {cap_before!r}"

    # Schema-adaptive 6-operation batch transaction
    mood_schema = tool_map["scene.set_mood"].get("inputSchema") or {}
    atmo_schema = tool_map["render.set_atmosphere"].get("inputSchema") or {}
    mesh_schema = tool_map["procedural.create_mesh"].get("inputSchema") or {}
    mat_schema = tool_map["material.create_procedural"].get("inputSchema") or {}
    light_schema = tool_map["light.spawn"].get("inputSchema") or {}
    cam_schema = tool_map["camera.set_view"].get("inputSchema") or {}
    batch_schema = tool_map["scene.batch_apply"].get("inputSchema") or {}

    mood_key = pick_prop(mood_schema, ("mood", "preset", "name"), "mood")
    mesh_shape_key = pick_prop(mesh_schema, ("shape", "primitive", "preset", "type"), "shape")
    mat_preset_key = pick_prop(mat_schema, ("preset", "kind", "type", "pattern"), "preset")
    light_type_key = pick_prop(light_schema, ("type", "kind", "light_type"), "type")
    cam_eye_key = pick_prop(cam_schema, ("eye", "position", "pos"), "eye")
    cam_tgt_key = pick_prop(cam_schema, ("target", "look_at"), "target")

    ops = [
        {"tool": "scene.set_mood", "arguments": {mood_key: "neon_rain"}},
        {"tool": "render.set_atmosphere", "arguments": {
            pick_prop(atmo_schema, ("fog_density", "density", "fog"), "fog_density"): 0.04,
            pick_prop(atmo_schema, ("sun_intensity", "intensity"), "sun_intensity"): 2.8,
        }},
        {"tool": "procedural.create_mesh", "arguments": {
            mesh_shape_key: "torus",
            pick_prop(mesh_schema, ("name",), "name"): "BatchHeroTorus",
            pick_prop(mesh_schema, ("position", "pos"), "position"): [0.0, 1.2, 0.0],
        }},
        {"tool": "material.create_procedural", "arguments": {
            mat_preset_key: "marble",
            pick_prop(mat_schema, ("name",), "name"): "BatchMarble",
            pick_prop(mat_schema, ("color", "base_color"), "base_color"): [0.25, 0.78, 0.95],
        }},
        {"tool": "light.spawn", "arguments": {
            light_type_key: "point",
            pick_prop(light_schema, ("position", "pos"), "position"): [2.0, 3.0, 2.0],
            pick_prop(light_schema, ("color",), "color"): [1.0, 0.55, 0.25],
            pick_prop(light_schema, ("intensity",), "intensity"): 18.0,
        }},
        {"tool": "camera.set_view", "arguments": {
            cam_eye_key: [3.5, 2.4, 4.5],
            cam_tgt_key: [0.0, 1.0, 0.0],
        }},
    ]

    ops_key = pick_prop(batch_schema, ("operations", "ops", "actions", "calls"), "operations")
    batch_res = client.call_tool("scene.batch_apply", {ops_key: ops})
    assert batch_res.get("ok") is True, f"scene.batch_apply failed: {batch_res!r}"
    if "undo_depth" in batch_res:
        assert int(batch_res["undo_depth"]) == 1, f"expected undo_depth==1 after 1 batch_apply: {batch_res!r}"

    q_after_batch = client.call_tool("ecs.query_entities", {})
    assert int(q_after_batch["count"]) > count0, f"expected entity count increase after batch_apply: {q_after_batch!r}"
    assert q_after_batch["state_hash"] != h0, "state_hash must change after batch_apply"

    cap_after = client.call_tool("render.capture_viewport", {
        "output_path": "captures/after_batch.png",
        "width": 320,
        "height": 180,
    })
    assert cap_after.get("width") == 320 and cap_after.get("height") == 180, f"bad after_batch capture: {cap_after!r}"

    # Case 4: single undo reverts entire scene.batch_apply transaction & visual viewport
    undo_res = client.call_tool("studio.undo_redo", {"action": "undo", "steps": 1})
    assert undo_res.get("applied_steps") == 1, f"expected 1 undo step to revert batch: {undo_res!r}"
    assert undo_res.get("state_hash") == h0, f"state_hash mismatch after undo: {undo_res!r} vs {h0!r}"
    if "undo_depth" in undo_res:
        assert int(undo_res["undo_depth"]) == 0, f"expected undo_depth==0 after reverting batch: {undo_res!r}"

    q_after_undo = client.call_tool("ecs.query_entities", {})
    assert int(q_after_undo["count"]) == count0, f"entity count mismatch after undo: {q_after_undo['count']} vs {count0}"
    assert q_after_undo["state_hash"] == h0, f"query state_hash mismatch after undo: {q_after_undo['state_hash']} vs {h0}"

    cap_undo = client.call_tool("render.capture_viewport", {
        "output_path": "captures/after_undo.png",
        "reference_path": "captures/before_batch.png",
        "width": 320,
        "height": 180,
    })
    assert cap_undo.get("width") == 320 and cap_undo.get("height") == 180, f"bad after_undo capture: {cap_undo!r}"
    assert cap_undo.get("has_flip_diff") is True, f"expected has_flip_diff=True comparing after_undo vs before_batch: {cap_undo!r}"
    flip_mean = float(cap_undo.get("flip_mean", 1.0))
    assert flip_mean <= 0.05, f"undo did not visually revert viewport to before_batch.png (flip_mean={flip_mean} > 0.05)"
PY

    if [[ "$py_rc" -eq 3 ]]; then
        local reason
        reason="$(grep '^CONTRACT_PENDING:' "$py_log" | head -n 1 | sed 's/^CONTRACT_PENDING: *//' || true)"
        [[ -n "$reason" ]] || reason="missing Art MCP v2 tools in tools/list"
        record_case_fail "$case3" "contract-pending: ${reason}"
        record_case_fail "$case4" "contract-pending: ${reason}"
        return
    elif [[ "$py_rc" -ne 0 ]]; then
        local err_msg
        err_msg="$(tail -n 5 "$py_log" | tr '\n' ' ')"
        record_case_fail "$case3" "MCP batch_apply flow failed (rc=${py_rc}): ${err_msg}"
        record_case_fail "$case4" "MCP undo flow aborted because batch_apply failed (rc=${py_rc})"
        return
    fi

    local png_before="${proj_dir}/captures/before_batch.png"
    local png_after="${proj_dir}/captures/after_batch.png"
    local png_undo="${proj_dir}/captures/after_undo.png"

    if ! validate_png_non_blank "$png_after" 320 180 8 --ignore-alpha; then
        record_case_fail "$case3" "after_batch.png invalid or blank"
    elif ! validate_png_diff "$png_before" "$png_after" 0.01 --ignore-alpha; then
        record_case_fail "$case3" "scene.batch_apply did not alter capture_viewport PNG"
    else
        record_case_pass "$case3"
    fi

    if ! validate_png_non_blank "$png_undo" 320 180 4 --ignore-alpha; then
        record_case_fail "$case4" "after_undo.png invalid or blank"
    elif ! validate_png_diff "$png_after" "$png_undo" 0.01 --ignore-alpha; then
        record_case_fail "$case4" "studio.undo_redo undo did not visibly change away from after_batch.png"
    else
        record_case_pass "$case4"
    fi
}

test_case_1_sketch_hotreload_shapes_tex_mats
test_case_2_sketch_hotreload_surfaceshader
test_case_3_and_4_studio_art_mcp_batch_and_undo

print_creative_summary
