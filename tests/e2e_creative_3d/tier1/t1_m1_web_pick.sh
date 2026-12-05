#!/usr/bin/env bash
# PHASES: m1
set -euo pipefail
source "$(dirname "$0")/../common/creative_helpers.sh"
make_isolated_tmp flint_web_pick
cd "$TMPD"

if command -v node >/dev/null; then
    node "$CREATIVE_COMMON_DIR/web_pick_tree_check.js"
    record_case_pass accelerated_triangle_picking_matches_scalar
fi

cat > scene.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

def main():
    var stage = Stage3D("Pick a surface")
    stage.set_camera(Vec3(0, 0, 5), Vec3(), 45)
    stage.set_background(Vec3())
    stage.set_environment_intensity(0)
    stage.sun(0, 45, Vec3(1, 1, 1), 0)
    _ = stage.add(box(4, 3, 0.5), mat_pbr(Vec3(1, 1, 1)), pos=Vec3(0, 0, -0.25))
    stage.run()
MOJO

cat > pick.mojo <<'MOJO'
from flint.core.math import Vec3
from flint.sketch.browser import key_down, set_emission, set_position, set_rotation, set_scale, state_get_int, state_set_int
from flint.sketch.browser_camera import PointerRay
from flint.sketch.browser_geometry import create_mesh, remove_mesh, set_triangle, set_uv, set_vertex
from flint.sketch.browser_pick import pick_pointer, pick_ray

def quad(draw: Int, offset: Float32):
    _ = set_vertex(draw, 0, offset - 1, -1, 0)
    _ = set_vertex(draw, 1, offset + 1, -1, 0)
    _ = set_vertex(draw, 2, offset + 1,  1, 0)
    _ = set_vertex(draw, 3, offset - 1,  1, 0)

def check_hits(draw: Int) -> Bool:
    var ray = PointerRay(Vec3(0.225, -0.4, 5), Vec3(0, 0, -3))
    var nearest = pick_ray(ray)
    if not nearest:
        return False
    var h = nearest.value()
    if (h.draw != draw or h.triangle != 0 or not h.has_uv or
        abs(h.uv.x - 0.7) > 0.001 or abs(h.uv.y - 0.35) > 0.001 or
        abs(h.distance - 4) > 0.001 or abs(h.position.x - 0.225) > 0.001 or
        abs(h.position.y + 0.4) > 0.001 or abs(h.position.z - 1) > 0.001):
        return False
    quad(draw, 3)
    var moved = pick_ray(PointerRay(Vec3(0, -3, 5), Vec3(0, 0, -1)))
    var exposed = pick_ray(ray)
    if not moved or moved.value().draw != draw or not exposed or exposed.value().draw != 0:
        return False
    quad(draw, 0)
    return not pick_ray(PointerRay(ray.origin, Vec3(0, 0, 1))) and not pick_ray(PointerRay(ray.origin, Vec3()))

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    if state_get_int(0) == 0:
        state_set_int(0, -1)
        var draw = create_mesh(4, 2)
        if draw < 0:
            return
        _ = set_triangle(draw, 0, 0, 1, 2)
        _ = set_triangle(draw, 1, 0, 2, 3)
        quad(draw, 0)
        _ = set_uv(draw, 0, 0, 0)
        _ = set_uv(draw, 1, 1, 0)
        _ = set_uv(draw, 2, 1, 1)
        _ = set_uv(draw, 3, 0, 1)
        set_position(draw, 0, 0, 1)
        set_rotation(draw, 0, 0, 90)
        set_scale(draw, -1, 0.75, 0)
        if not check_hits(draw):
            return
        state_set_int(0, draw)
    var front = state_get_int(0)
    if front < 0:
        return
    if key_down(68):
        _ = remove_mesh(front)
    set_emission(0, 0, 0, 0)
    set_emission(front, 0, 0, 0)
    var hit = pick_pointer()
    if hit:
        if hit.value().draw == front:
            set_emission(front, 0, 1, 0)
        elif hit.value().draw == 0:
            set_emission(0, 0, 0, 1)
MOJO

bash "$ROOT/tools/flint.sh" sketch scene.mojo --web-runtime pick.mojo --out pick.html --release
python3 "$CREATIVE_COMMON_DIR/web_runtime_check.py" pick.html
record_case_pass nearest_triangle_callback_compiles

browser="${FLINT_BROWSER:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -n "$browser" ]]; then
    python3 - "$CREATIVE_COMMON_DIR" "$browser" <<'PY'
import base64
from pathlib import Path
import sys
import time
sys.path.insert(0, sys.argv[1])
from png_inspect import decode_and_validate_png
from web_runtime_check import chrome

url = Path("pick.html").resolve().as_uri()
with chrome(sys.argv[2]) as api:
    api.call("Page.enable")
    api.call("Network.enable")
    api.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    api.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
    api.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
    api.call("Page.navigate", url=url)
    stop = time.monotonic() + 20
    while not api.evaluate('document.querySelector("footer span")?.textContent.includes("Right-drag")'):
        assert time.monotonic() < stop, api.evaluate('document.querySelector("#error")?.textContent')
        time.sleep(0.05)

    def picked(x, channel):
        api.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=180)
        stop = time.monotonic() + 10
        while time.monotonic() < stop:
            error = api.evaluate('document.querySelector("#error").textContent')
            assert not error, error
            png = api.call("Page.captureScreenshot", clip={"x": x, "y": 180, "width": 1, "height": 1, "scale": 1})
            Path("pick.png").write_bytes(base64.b64decode(png["data"]))
            rgb = decode_and_validate_png("pick.png")["rgba"][:3]
            if rgb[channel] > max(70, 40 + max(rgb[i] for i in range(3) if i != channel)):
                return
            time.sleep(0.1)
        raise AssertionError((x, channel, rgb))

    picked(320, 1)  # Foreground quad covers a captured mesh.
    picked(450, 2)  # Pointer leaves the quad and reaches the rear mesh.
    api.call("Input.dispatchKeyEvent", type="keyDown", key="d", code="KeyD", windowsVirtualKeyCode=68)
    picked(320, 2)  # Removing the quad exposes the mesh immediately.
    assert api.resource_urls == {url}, api.resource_urls
PY
    record_case_pass world_transformed_edited_triangles_and_interpolated_uvs
    record_case_pass offline_pointer_selects_nearest_surviving_draw
elif [[ "${FLINT_REQUIRE_BROWSER:-0}" == 1 ]]; then
    record_case_fail browser_triangle_picking "Chrome or Chromium is required"
fi
print_creative_summary
