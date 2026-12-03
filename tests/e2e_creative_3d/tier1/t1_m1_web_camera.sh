#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_camera
cd "$TMPD"

cat > perspective.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_emissive
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Pointer ray")
    stage.set_camera(Vec3(3, 4, 6), Vec3(), 43)
    stage.set_background(Vec3())
    _ = stage.add(box(0.26, 0.26, 0.26), mat_emissive(Vec3(1, 0, 0), 1.5))
    stage.run()
MOJO
sed '/stage.set_camera/a\    _ = stage.set_orthographic(5)' perspective.mojo > orthographic.mojo

cat > marker.mojo <<'MOJO'
from flint.sketch.browser import set_position
from flint.sketch.browser_camera import PointerRay, pointer_ray
from flint.core.math import Vec3

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var ray = pointer_ray()
    if ray:
        var r = ray.value()
        var hit = r.intersect_y(0)
        if (hit and not r.intersect_y(r.origin.y - r.direction.y) and
                not PointerRay(Vec3(0, 1, 0), Vec3(1, 0, 0)).intersect_y(0)):
            var p = hit.value()
            set_position(0, p.x, p.y, p.z)
            return
    set_position(0, 0, -100, 0)
MOJO

for projection in perspective orthographic; do
    bash "$ROOT/tools/flint.sh" sketch "$projection.mojo" --web-runtime marker.mojo --out "$projection.html" --release
done

browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 - "$CREATIVE_COMMON_DIR" "$browser" <<'PY'
import base64
import sys
import time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from png_inspect import decode_and_validate_png
from web_runtime_check import chrome

with chrome(sys.argv[2]) as api:
    api.call("Page.enable")
    api.call("Network.enable")
    api.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    api.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
    api.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])

    def camera_forward():
        return api.evaluate("""(() => {
            const gl = document.querySelector('canvas').getContext('webgl2');
            const program = gl.getParameter(gl.CURRENT_PROGRAM);
            return Array.from(gl.getUniform(program, gl.getUniformLocation(program, 'forward')));
        })()""")

    def marker_at(x, y):
        api.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            error = api.evaluate('document.querySelector("#error")?.textContent')
            assert not error, error
            sample = api.call("Page.captureScreenshot", clip={"x": x, "y": y, "width": 2, "height": 2, "scale": 1})
            Path("marker.png").write_bytes(base64.b64decode(sample["data"]))
            r, g, b = decode_and_validate_png("marker.png")["rgba"][:3]
            if r > 90 and r > max(g,b) + 35:
                return
            time.sleep(.06)
        raise AssertionError(f"{projection} marker missed pointer at ({x}, {y}): rgb={(r,g,b)}")

    for projection in ("perspective", "orthographic"):
        api.call("Page.navigate", url=Path(projection + ".html").resolve().as_uri())
        deadline = time.monotonic() + 15
        while not api.evaluate('document.querySelector("footer span")?.textContent.includes("Right-drag")'):
            error = api.evaluate('document.querySelector("#error")?.textContent')
            assert not error and time.monotonic() < deadline, error
            time.sleep(.05)
        marker_at(200, 190)
        marker_at(453, 241)
        initial = camera_forward()
        api.call("Input.dispatchMouseEvent", type="mousePressed", x=453, y=241, button="right", buttons=2, clickCount=1)
        api.call("Input.dispatchMouseEvent", type="mouseMoved", x=270, y=250, button="right", buttons=2)
        deadline = time.monotonic() + 5
        while sum(abs(a-b) for a,b in zip(initial, camera_forward())) < .2:
            assert time.monotonic() < deadline, "right drag did not orbit the rendered camera"
            time.sleep(.05)
        api.call("Input.dispatchMouseEvent", type="mouseReleased", x=270, y=250, button="right", buttons=0, clickCount=1)
        orbited = camera_forward()
        api.call("Input.dispatchMouseEvent", type="mouseWheel", x=270, y=250, deltaX=0, deltaY=-350)
        marker_at(453, 241)
        api.call("Input.dispatchMouseEvent", type="mousePressed", x=453, y=241, button="left", buttons=1, clickCount=1)
        api.call("Input.dispatchMouseEvent", type="mouseMoved", x=190, y=170, button="left", buttons=1)
        api.call("Input.dispatchMouseEvent", type="mouseReleased", x=190, y=170, button="left", buttons=0, clickCount=1)
        marker_at(190, 170)
        assert camera_forward() == orbited, "primary pointer input continued a completed orbit"
PY
    record_case_pass perspective_pointer_ray_after_orbit_and_zoom
    record_case_pass orthographic_pointer_ray_after_orbit_and_zoom
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail projected_marker "Chrome or Chromium is required"
else
    record_case_pass compiled_perspective_and_orthographic_picking
fi
print_creative_summary
