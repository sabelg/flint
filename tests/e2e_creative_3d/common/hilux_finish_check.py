"""Capture and compare the native, browser and optional Cycles Hilux finish cards."""
import argparse
import base64
import contextlib
from pathlib import Path
from statistics import mean
import tempfile
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def capture(page, destination, browser):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.chdir(tmp), chrome(browser) as tab:
        tab.call("Page.enable")
        tab.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
        tab.call("Page.navigate", url=page.as_uri())
        deadline = time.monotonic() + 20
        while not tab.evaluate("!!window.flintViewer"):
            error = tab.evaluate("document.querySelector('#error')?.textContent")
            assert not error and time.monotonic()<deadline, error or "Failed to render finish card"
            time.sleep(.05)
        tab.evaluate("document.querySelectorAll('footer,h1').forEach(e=>e.style.display='none')")
        image = tab.call("Page.captureScreenshot",format="png")
        destination.write_bytes(base64.b64decode(image["data"]))


def measure(path):
    image = decode_and_validate_png(str(path))
    assert (image["width"],image["height"]) == (640,360)
    raw = image["rgba"]

    def pixel(x,y):
        p = (640*y+x)*4
        return tuple(raw[p:p+3])

    samples = []
    for cx in (170,320,470):
        # Body color from a central disk, away from the high-contrast silhouette.
        disk = [pixel(x,y) for y in range(140,216) for x in range(cx-45,cx+46)
                if (x-cx)**2+(y-180)**2<45**2]
        region = [(x,y,pixel(x,y)) for x in range(cx-39,cx+12) for y in range(139,170)]
        cool = [p for p in region if p[2][2]>1.07*p[2][0]]
        assert cool, f"Missing strip reflection on swatch at {cx}"
        threshold = sorted(p[2][2] for p in cool)[int(len(cool)*.8)]
        highlight = [p for p in cool if p[2][2]>=threshold]
        samples.append(([round(mean(v[i] for v in disk)) for i in range(3)],
                        [round(mean(p[i] for p in highlight),1) for i in (0,1)],
                        max(p[2][2] for p in highlight)))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page",type=Path)
    parser.add_argument("native_png",type=Path)
    parser.add_argument("web_png",type=Path)
    parser.add_argument("--cycles",type=Path)
    parser.add_argument("--browser",default="google-chrome")
    args = parser.parse_args()
    capture(args.page.resolve(),args.web_png.resolve(),args.browser)
    native, web = measure(args.native_png),measure(args.web_png)
    refs = {"Native":native,"Web":web}
    if args.cycles:
        refs["Cycles"] = measure(args.cycles)
    for engine,swatches in refs.items():
        print(f"{engine} (mean RGB, highlight x/y, peak blue): {swatches}")
        for i in range(3):
            assert max(abs(x-y) for x,y in zip(native[i][1],swatches[i][1]))<4, "Camera or probe orientation changed"
    for i in (0,2):
        assert max(abs(x-y) for x,y in zip(native[i][0],web[i][0]))<=12, "Opaque material mismatch"
    assert abs(native[1][2]-web[1][2])<=20, "Transparent glazing lost its surface reflection"
