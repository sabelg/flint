"""Touch regression for independent panels and walking through the Covered Market entrance."""
import base64
from io import BytesIO
from math import dist
from pathlib import Path
import sys
import tempfile
import time

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/e2e_opaque/r1_r7_suite"))
from py_verify import _launch_chrome


def exercise(browser, url):
    browser.call("Page.enable")
    browser.call("Runtime.enable")
    browser.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
    browser.call("Emulation.setTouchEmulationEnabled", enabled=True)
    browser.call("Page.navigate", url=url)
    deadline = time.monotonic() + 30
    while browser.evaluate("document.querySelector('canvas')?.dataset.ready") != "yes":
        assert time.monotonic() < deadline, "district failed to load"
        time.sleep(.1)

    def press(x, y, duration=0):
        browser.call("Input.dispatchTouchEvent", type="touchStart", touchPoints=[{"x": x, "y": y}])
        if duration:
            time.sleep(duration)
        browser.call("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])

    def image():
        png = browser.call("Page.captureScreenshot", format="png")["data"]
        return Image.open(BytesIO(base64.b64decode(png))).convert("RGB")

    def operate(point, feedback):
        press(*point)
        time.sleep(.45)
        assert browser.evaluate("document.querySelector('#feedback').textContent") == feedback
        return image()

    def position():
        return browser.evaluate("""(()=>{
            const gl=document.querySelector('canvas').getContext('webgl2');
            const program=gl.getParameter(gl.CURRENT_PROGRAM);
            return Array.from(gl.getUniform(program,gl.getUniformLocation(program,'eye')));
        })()""")

    press(60, 32)
    time.sleep(.3)
    assert browser.evaluate("document.querySelector('#walk').getAttribute('aria-pressed')") == "true"
    initial = image()
    door, window = (195, 435), (345, 428)
    door_rect, window_rect = (169, 396, 221, 478), (302, 372, 382, 449)
    door_open = operate(door, "Door opened")
    both_open = operate(window, "Window opened")
    for before, after, moving, still in [(initial, door_open, door_rect, window_rect),
                                         (door_open, both_open, window_rect, door_rect)]:
        delta = ImageChops.difference(before, after)
        assert delta.crop(moving).getbbox() and not delta.crop(still).getbbox()
    operate(door, "Door closed")
    restored = operate(window, "Window closed")
    for region in (door_rect, window_rect):
        assert not ImageChops.difference(initial.crop(region), restored.crop(region)).getbbox()

    forward = browser.evaluate("""(()=>{
        const r=document.querySelector('[data-step=forward]').getBoundingClientRect();
        return [r.x+r.width/2,r.y+r.height/2];
    })()""")
    origin = position()
    for _ in range(12):
        last = position()
        press(*forward, duration=.55)
        if dist(origin, position()) > 7.7 and dist(last, position()) < .015:
            break
    stopped = position()
    assert 7.7 < dist(origin, stopped) < 8
    press(*forward, duration=.5)
    assert dist(stopped, position()) < .04
    operate(door, "Door opened")
    press(*forward, duration=1.5)
    assert dist(stopped, position()) > 1.7
    assert not browser.exceptions, browser.exceptions


if __name__ == "__main__":
    default = (ROOT / "examples/art_gallery/oxford-district/index.html").as_uri()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with _launch_chrome("/usr/bin/google-chrome", Path(tmp)) as browser:
            exercise(browser, sys.argv[1] if len(sys.argv) > 1 else default)
    print("Oxford touch controls, independent glazing and door poses, and doorway traversal passed.")
