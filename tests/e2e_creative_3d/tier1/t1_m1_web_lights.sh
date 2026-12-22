#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_lights
cd "$TMPD"

cat > scene.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Light study")
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 45)
    stage.set_background(Vec3())
    stage.set_environment_intensity(0)
    stage.sun(30, 45, Vec3(1, 1, 1), 0)
    _ = stage.add(box(2, 2, 1), mat_pbr(Vec3(1, 1, 1)))
    _ = stage.point_light(Vec3(0, 0, 2), Vec3(1, 0, 0), 6)
    _ = stage.spot_light(Vec3(8, 8, 8), Vec3(9, 9, 9), Vec3(1, 1, 1), 1, 2)
    stage.run()
MOJO

cat > score.mojo <<'MOJO'
from flint.sketch.browser import key_down, pointer_down, state_get, state_set
from flint.sketch.browser_lights import add_point_light, remove_point_light, set_point_light

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var step = Int(state_get(0))
    if step == 0:
        if set_point_light(1, 0, 0, 2, 0, 1, 0) or remove_point_light(0):
            return  # Captured spots keep their cone and captured rows stay in place.
        var light = add_point_light(8, 0, 2, 0, 0, 1, 6, 2)
        if light < 0 or not set_point_light(0, 0, 0, 2, 0, 1, 0, 6):
            return
        state_set(1, Float32(light))
        state_set(0, 1)
    elif step == 1 and key_down(66):
        _ = set_point_light(0, 0, 0, 2, 0, 1, 0, 0)
        if set_point_light(Int(state_get(1)), 0, 0, 2, 0, 0, 1, 6):
            state_set(0, 2)
    elif step == 2 and pointer_down():
        var light = Int(state_get(1))
        # Edit and immediately remove before upload; the replacement reuses this GPU row.
        _ = set_point_light(light, 0, 0, 2, 1, 0, 0, 6)
        if remove_point_light(light) and add_point_light(0, 0, 2, 1, 0, 0, 6) >= 0:
            # A stale handle must not edit the replacement.
            _ = set_point_light(light, 0, 0, 2, 0, 1, 0, 6)
            state_set(0, 3)
MOJO

bash "$ROOT/tools/flint.sh" sketch scene.mojo --web-runtime score.mojo --out lights.html --release
python3 "$CREATIVE_COMMON_DIR/web_runtime_check.py" lights.html
record_case_pass point_light_callback_compiles_to_wasm

browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 - "$CREATIVE_COMMON_DIR" "$browser" <<'PY'
import base64
from pathlib import Path
import sys
import time
sys.path.insert(0, sys.argv[1])
from web_runtime_check import chrome
from png_inspect import decode_and_validate_png

page = Path("lights.html").resolve().as_uri()
with chrome(sys.argv[2]) as api:
    api.call("Page.enable")
    api.call("Network.enable")
    api.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    api.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
    api.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
    api.call("Page.navigate", url=page)

    def assert_lit(channel):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            error = api.evaluate('document.querySelector("#error")?.textContent')
            assert not error, error
            sample = api.call("Page.captureScreenshot", clip={"x": 318, "y": 178, "width": 4, "height": 4, "scale": 1})
            Path("swatch.png").write_bytes(base64.b64decode(sample["data"]))
            rgb = list(decode_and_validate_png("swatch.png")["rgba"][:3])
            if rgb[channel] > 80 and all(rgb[channel] > rgb[k] + 35 for k in range(3) if k != channel):
                return
            time.sleep(.05)
        raise AssertionError((channel, rgb))

    assert_lit(1)
    api.call("Input.dispatchKeyEvent", type="keyDown", key="b", code="KeyB")
    assert_lit(2)
    api.call("Input.dispatchKeyEvent", type="keyUp", key="b", code="KeyB")
    api.call("Input.dispatchMouseEvent", type="mousePressed", x=320, y=180, button="left", buttons=1, clickCount=1)
    assert_lit(0)
    assert api.resource_urls == {page}, api.resource_urls
    # Use a three-row GPU limit to exercise compaction and capacity at a boundary.
    assert api.evaluate("""(() => {
      const { imports: l } = window.FlintWebRuntime.createFlintLights(new Float32Array(16), 3);
      const a = [0, 0, 2, 1, 0, 0, 6, 8];
      const i = l.flint_add_point_light(...a), j = l.flint_add_point_light(...a);
      if (i !== 1 || j !== 2 || l.flint_add_point_light(...a) !== -1) return false;
      if (!l.flint_remove_point_light(i) || l.flint_remove_point_light(i)) return false;
      const k = l.flint_add_point_light(...a);
      return k > j && l.flint_set_point_light(j, ...a) && !l.flint_set_point_light(i, ...a)
        && !l.flint_set_point_light(k, NaN, ...a.slice(1)) && !l.flint_remove_point_light(0);
    })()""")
PY
    record_case_pass captured_and_runtime_light_changes_reach_pixels
    record_case_pass light_capacity_reuse_and_stable_handles
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail offline_light_pixels "Chrome or Chromium is required"
fi
print_creative_summary
