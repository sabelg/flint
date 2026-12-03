#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_runtime
cd "$TMPD"

cat > scene.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D


def main():
    var stage = Stage3D("Offline input")
    stage.set_background(Vec3())
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 45)
    stage.sun(0, 25, Vec3(1, 1, 1), 2)
    var neutral = mat_pbr(Vec3(0.4, 0.4, 0.4))
    for i in range(2):
        _ = stage.add(box(0.8, 0.8, 0.8), neutral, pos=Vec3(Float32(i) * 1.6 - 0.8, 0, 0))
    stage.run()
MOJO

cat > behavior.mojo <<'MOJO'
from flint.sketch.browser import key_down, pointer_down, pointer_x, pointer_y, set_color, set_position, state_get, state_set


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if key_down(88):
        var values: Array[Float32, 2] = [0.25, 0.75]
        state_set(3, values[Int(pointer_x() * 8)])
    var mode = state_get(0)
    if key_down(66) and dt > 0 and time > 0:
        mode = 1
    if pointer_down() and pointer_x() > 0.65 and pointer_y() < 0.4:
        mode = 2
    state_set(0, mode)
    state_set(-1, 1)
    state_set(256, 1)
    if state_get(-1) != 0 or state_get(256) != 0:
        return
    for draw in range(2):
        var x = Float32(draw) * 1.6 - 0.8
        if mode == 2:
            x += 0.9
            set_color(draw, 1, 0.01, 0.01)
        elif mode == 1:
            set_color(draw, 0.01, 0.01, 1)
        else:
            set_color(draw, 0.01, 1, 0.01)
        set_position(draw, x, 0, 0)
MOJO

bash "$ROOT/tools/flint.sh" sketch scene.mojo --web-runtime behavior.mojo --out demo.html --release

# The browser sees only the exported file. Its own profile is empty and networking is disabled.
mkdir offline
mv demo.html offline/
checker="$CREATIVE_COMMON_DIR/web_runtime_check.py"
python3 "$checker" offline/demo.html
record_case_pass single_frame_scene_and_compiled_wasm_export
cp offline/demo.html published.html

cat > wrong_abi.mojo <<'MOJO'
@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C") -> Float32:
    return dt + time
MOJO

cat > native_call.mojo <<'MOJO'
from std.ffi import external_call
from flint.sketch.browser import state_set

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    state_set(0, Float32(external_call["getpid", Int32]()) + dt + time)
MOJO

reject_export() {
    local callback="$1" diagnostic="$2" name="$3"
    if bash "$ROOT/tools/flint.sh" sketch scene.mojo --web-runtime "$callback" --out offline/demo.html --release >error.log 2>&1; then
        record_case_fail "$name" "Invalid callback was published"
    elif ! grep -Fq "$diagnostic" error.log; then
        cat error.log >&2
        record_case_fail "$name" "Expected diagnostic containing $diagnostic"
    elif ! cmp -s published.html offline/demo.html; then
        record_case_fail "$name" "The previously published HTML changed"
    else
        record_case_pass "$name"
    fi
}
reject_export wrong_abi.mojo 'Export flint_frame(dt: Float32, time: Float32)' wrong_abi_preserves_published_html
reject_export native_call.mojo 'undefined symbol: getpid' native_ffi_preserves_published_html

browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 "$checker" offline/demo.html "$browser"
    record_case_pass offline_wasm_loops_state_keyboard_pointer_and_pause
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail offline_wasm_loops_state_keyboard_pointer_and_pause "Chrome or Chromium is required"
fi
print_creative_summary
