"""Reproduce the Sunset Farm culling and two-thumb experiments in headless Chrome.

Run with Python 3.11+ and Chrome after running examples/sketches/sunset_farm/build.sh.
An optional page path selects another build of the same farm. The production page
stays untouched. This compares a repeatable route and input behavior on SwiftShader.
"""
import argparse
import base64
import contextlib
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/e2e_creative_3d/common"))
from png_inspect import decode_and_validate_png
from web_runtime_check import chrome

# Observe the public presentation API. Both navigation modes use the shipped
# renderer, take, input handlers and UI. Only the reference disables culling.
PROBE = """
<script>
const farmOptions = window.flintPresentation;
farmOptions.frustumCulling = location.search !== "?baseline";
farmOptions.instancing = location.search !== "?baseline";
const mountFarm = farmOptions.mount;
farmOptions.mount = options => mountFarm({...options, setView(eye,target,...rest) {
  const delta = target.map((v,i) => v-eye[i]), length = Math.hypot(...delta);
  window.farmPose = {eye:[...eye], forward:delta.map(v => v/length)};
  return options.setView(eye,target,...rest);
}});
</script>
"""


def load_pose(api, page, mode):
    api.call("Page.navigate", url=f"{page.as_uri()}?{mode}")
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        frame = api.evaluate("({mode:location.search, ...window.farmPose, "
                             "...document.querySelector('canvas')?.flintStats})")
        if frame.get("mode") == "?" + mode and frame.get("considered") and frame.get("forward"):
            return frame
        time.sleep(0.1)
    raise RuntimeError(f"The {mode} farm view did not render: " +
                       str(api.evaluate("document.querySelector('#error')?.textContent")))


def capture(api, name):
    result = api.call("Page.captureScreenshot", format="png")
    path = Path(name + ".png")
    path.write_bytes(base64.b64decode(result["data"]))
    return decode_and_validate_png(str(path))


def route(api, page, mode):
    initial = load_pose(api, page, mode)
    shots = [("start", initial, capture(api, mode + "-start"))]
    touch(api, "Start", [(1, 160, 350)])
    touch(api, "Move", [(1, 300, 350)])
    touch(api, "End", [])
    for name, button in [("turn", None), ("object", "locate"), ("map", "map")]:
        if button:
            api.evaluate(f"document.getElementById('{button}').click(); "
                         "new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        stats = api.evaluate("({...document.querySelector('canvas').flintStats, ...farmPose})")
        shots.append((name, stats, capture(api, mode + "-" + name)))
    assert shots[0][1]["forward"] != shots[1][1]["forward"]
    assert shots[1][1]["eye"] != shots[2][1]["eye"] != shots[3][1]["eye"]
    return shots


def test_culling(api, page):
    original = route(api, page, "baseline")
    culled = route(api, page, "cull")
    for (name, before, first), (_, after, second) in zip(original, culled):
        assert before["eye"] == after["eye"] and before["forward"] == after["forward"]
        assert before["considered"] == after["considered"]
        assert before["culled"] == 0
        assert 0 < after["drawCalls"] <= before["drawCalls"] - after["culled"]
        assert first["width"] == second["width"] and first["height"] == second["height"]
        assert first["rgba"] == second["rgba"], f"Culling changed {name} screenshot pixels"
        print(f"{name}: draws {before['drawCalls']} -> {after['drawCalls']}, "
              f"triangles {before['triangles']} -> {after['triangles']}, "
              f"identical {first['width']} x {first['height']} pixels")
    assert culled[0][1]["culled"] > 0


def touch(api, kind, points):
    api.call("Input.dispatchTouchEvent", type="touch" + kind,
             touchPoints=[dict(id=i, x=x, y=y, radiusX=2, radiusY=2) for i, x, y in points])
    api.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def turn_angle(api, page, order):
    initial = load_pose(api, page, order)["forward"]
    rect = api.evaluate("document.querySelector('#pad').getBoundingClientRect().toJSON()")
    assert rect["width"] and rect["height"], "Touch joystick is hidden"
    pad = (1, rect["x"] + rect["width"]/2, rect["y"] + rect["height"]/2)
    look = (2, 200, 400)
    moved = (2, 280, 400)
    if order == "single":
        touch(api, "Start", [look])
        touch(api, "Move", [moved])
    elif order == "pad-first":
        touch(api, "Start", [pad])
        touch(api, "Start", [pad, look])
        touch(api, "Move", [pad, moved])
    else:
        touch(api, "Start", [look])
        touch(api, "Start", [look, pad])
        touch(api, "Move", [moved, pad])
    touch(api, "End", [])
    final = api.evaluate("farmPose.forward")
    cosine = sum(a*b for a, b in zip(initial, final))
    return math.degrees(math.acos(min(1, max(-1, cosine))))


def test_cancellation(api):
    pad = api.evaluate("document.querySelector('#pad').getBoundingClientRect().toJSON()")
    center = (1, pad["x"] + pad["width"]/2, pad["y"] + pad["height"]/2)
    active = (1, center[1]+20, center[2])
    secondary = (2, 190, 300)
    touch(api, "Start", [active])
    touch(api, "Start", [active, secondary])
    assert api.evaluate("Boolean(document.querySelector('#pad b').style.transform)")
    touch(api, "Cancel", [])
    assert not api.evaluate("Boolean(document.querySelector('#pad b').style.transform)")
    before = api.evaluate("farmPose")
    touch(api, "Start", [secondary])
    touch(api, "Move", [(2, 270, 300)])
    touch(api, "End", [])
    after = api.evaluate("farmPose")
    assert before["eye"] == after["eye"], "A cancelled joystick kept moving"
    assert before["forward"] != after["forward"], "A cancelled look owner blocked a new thumb"
    print("Cancelled both active touches, stopped movement, and reassigned look.")


def test_interruptions(api):
    center = (2, 200, 230)
    stick = "document.querySelector('#pad b').style.transform"

    def hold_both():
        pad = api.evaluate("document.querySelector('#pad').getBoundingClientRect().toJSON()")
        active = (1, pad["x"] + .7*pad["width"], pad["y"] + .5*pad["height"])
        touch(api, "Start", [active])
        touch(api, "Start", [active, center])
        assert api.evaluate(stick), "Joystick did not capture the first thumb"

    def verify_reset():
        api.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        assert not api.evaluate(stick), "The interrupted joystick remained active"
        before = api.evaluate("farmPose")
        touch(api, "Cancel", [])
        assert before == api.evaluate("farmPose"), "Camera kept moving after interruption"
        assert selected == api.evaluate("document.querySelector('#object').value")

    selected = api.evaluate("document.querySelector('#object').value")
    hold_both()
    api.call("Emulation.setDeviceMetricsOverride", width=919, height=412, deviceScaleFactor=1,
             mobile=True, screenOrientation={"type":"landscapePrimary", "angle":90})
    verify_reset()
    hold_both()
    farm = api.call("Target.getTargetInfo")["targetInfo"]["targetId"]
    other = api.call("Target.createTarget", url="about:blank", background=False)["targetId"]
    api.call("Target.activateTarget", targetId=other)
    assert api.evaluate("document.hidden")
    api.call("Target.activateTarget", targetId=farm)
    verify_reset()
    api.call("Target.closeTarget", targetId=other)
    print("Rotation and switching away and back released both controls and retained selection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", nargs="?", type=Path, default=ROOT / "build/web/sunset-farm.html")
    parser.add_argument("--chrome", default=shutil.which("google-chrome") or shutil.which("chromium"))
    args = parser.parse_args()
    if not args.chrome:
        parser.error("Chrome was not found. Pass its executable with --chrome.")
    source = args.page.read_text()
    marker = '<script id="take"'
    if source.count(marker) != 1:
        parser.error("Expected a generated Flint farm page containing one baked take.")
    with tempfile.TemporaryDirectory(prefix="flint-farm-research-") as tmp, contextlib.chdir(tmp):
        page = Path(tmp) / "farm.html"
        page.write_text(source.replace(marker, PROBE + marker))
        with chrome(args.chrome) as api:
            api.call("Page.enable")
            api.call("Emulation.setDeviceMetricsOverride", width=412, height=919,
                     deviceScaleFactor=1, mobile=True, screenOrientation={"type":"portraitPrimary", "angle":0})
            api.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=5)
            test_culling(api, page)
            turns = {order: turn_angle(api, page, order) for order in ("single","pad-first","look-first")}
            print("80 px drag, " + ", ".join(f"{k} {v:.2f}°" for k,v in turns.items()))
            assert turns["single"] > 1, "Single-pointer positive control failed"
            assert abs(turns["single"] - turns["look-first"]) < 0.5, "Look-first control failed"
            assert abs(turns["single"] - turns["pad-first"]) < 0.5, "Joystick-first look failed"
            test_cancellation(api)
            test_interruptions(api)


if __name__ == "__main__":
    main()
