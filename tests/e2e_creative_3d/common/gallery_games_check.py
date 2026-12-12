"""Exercise all five gallery games from their public entry points at desktop and phone sizes.

Pass a served gallery URL as the first argument. Set CHROME to select a browser.
"""

import argparse
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.parse import urljoin

from web_runtime_check import chrome

GAMES = ("pocket-post", "versewood", "ion-ribbon", "switchyard", "dust-run")
RACING = {"ion-ribbon", "dust-run"}
# Keep a read-only view of the game's Mojo state. All input goes through its real UI.
PROBE = """
let presentation;
Object.defineProperty(window, 'flintPresentation', {
  get: () => presentation,
  set(value) {
    const mount = value.mount;
    value.mount = api => { window.gameRead = api.read; return mount(api); };
    presentation = value;
  }
});
window.gameErrors = [];
addEventListener('error', e => { if (e.message) gameErrors.push(e.message); });
addEventListener('unhandledrejection', e => gameErrors.push(String(e.reason)));
"""


def wait(api, expression, timeout=18):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if api.evaluate(expression):
            return
        time.sleep(.08)
    raise AssertionError((expression, api.evaluate("document.body.innerText.slice(0,600)")))


def touch(api, event, points):
    api.call("Input.dispatchTouchEvent", type=event, touchPoints=points)


def center(api, selector):
    x, y = api.evaluate(f"""(() => {{
        const box = document.querySelector('{selector}').getBoundingClientRect();
        return [box.x + box.width / 2, box.y + box.height / 2];
    }})()""")
    return {"x": x, "y": y}


def check_game(api, base, slug, mobile):
    # Follow the actual card on each run, including its relative URL.
    api.call("Page.navigate", url=base)
    card = f"document.querySelector('article a[href=\"{slug}.html\"]')"
    wait(api, card + " !== null")
    api.evaluate(card + ".click()")
    wait(api, "window.gameRead && document.querySelector('canvas')?.flintStats?.drawCalls > 0")
    assert api.evaluate("document.documentElement.scrollWidth <= innerWidth"), slug
    is_race = slug in RACING
    if is_race:
        wait(api, "document.querySelector('.primary') && !document.querySelector('.primary').disabled")
        api.evaluate("document.querySelector('.primary').click()")
        wait(api, "gameRead(0) === 1 && gameRead(3) > 1")
    if mobile:
        if slug == "versewood":
            point = {"x": 190, "y": 415}
            touch(api, "touchStart", [point])
            touch(api, "touchMove", [{"x": point["x"] + 70, "y": point["y"]}])
        else:
            selector = '[data-key="right"]' if is_race else '[data-dir="right"]'
            touch(api, "touchStart", [center(api, selector)])
    else:
        api.call("Input.dispatchKeyEvent", type="keyDown", code="KeyD", key="d")
    if is_race:
        wait(api, "gameRead(7) > .5")
    else:
        x = api.evaluate("gameRead(1)")
        wait(api, f"Math.abs(gameRead(1) - ({x})) > .16")
    if mobile:
        touch(api, "touchEnd", [])
    else:
        api.call("Input.dispatchKeyEvent", type="keyUp", code="KeyD", key="d")
    if is_race:
        wait(api, "Math.abs(gameRead(7)) < .01")
        api.evaluate("document.querySelector('.pause').click()")
        wait(api, "gameRead(0) === 3")
    assert not api.evaluate("gameErrors"), (slug, api.evaluate("gameErrors"))
    assert not api.evaluate("document.querySelector('canvas').flintStats.contextLosses"), slug
    print(f"{slug} passed {'touch' if mobile else 'keyboard'} play", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--hardware", action="store_true")
    args = parser.parse_args()
    exe = os.getenv("CHROME") or shutil.which("google-chrome") or shutil.which("chromium")
    if not exe:
        parser.error("Chrome or Chromium is required")
    base = urljoin(args.url.rstrip("/") + "/", "index.html")
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        os.chdir(directory)
        try:
            with chrome(exe, hardware=args.hardware) as browser:
                browser.call("Page.enable")
                browser.call("Page.addScriptToEvaluateOnNewDocument", source=PROBE)
                for mobile in (False, True):
                    browser.call("Emulation.setDeviceMetricsOverride",
                                 width=412 if mobile else 1120, height=850 if mobile else 690,
                                 deviceScaleFactor=1, mobile=mobile)
                    browser.call("Emulation.setTouchEmulationEnabled", enabled=mobile)
                    for slug in GAMES:
                        check_game(browser, base, slug, mobile)
        finally:
            os.chdir(previous)
