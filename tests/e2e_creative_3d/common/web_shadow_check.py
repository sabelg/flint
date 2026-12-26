"""Check sun shadows on a separate floor in an offline exported sketch."""
import base64
from pathlib import Path
import sys
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def verify(page, executable):
    with chrome(executable) as browser:
        browser.call("Page.enable")
        browser.call("Network.enable")
        browser.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
        browser.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
        browser.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
        browser.call("Page.navigate", url=page.resolve().as_uri())

        def key(letter, down):
            browser.call("Input.dispatchKeyEvent", type="keyDown" if down else "keyUp",
                         key=letter.lower(), code="Key" + letter, windowsVirtualKeyCode=ord(letter))

        def floor_pixels():
            # The camera looks down at 60 px per world unit. The elevated
            # opaque and cutout boxes sit at x=320, but the 45-degree sun
            # projects their silhouettes 90 pixels to the right onto the floor.
            image = browser.call("Page.captureScreenshot", format="png", clip={
                "x": 410, "y": 126, "width": 1, "height": 109, "scale": 1,
            })
            path = Path("shadow-floor.png")
            path.write_bytes(base64.b64decode(image["data"]))
            rgba = decode_and_validate_png(str(path))["rgba"]
            return tuple(sum(rgba[y*4:y*4+3]) / 3 for y in (0, 108))

        def expect(check, label):
            stop = time.monotonic() + 12
            while time.monotonic() < stop:
                error = browser.evaluate('document.querySelector("#error")?.textContent')
                assert not error, error
                levels = floor_pixels()
                if check(*levels):
                    return levels
                time.sleep(0.05)
            raise AssertionError(f"{label}: floor luminance was {levels}")

        deadline = time.monotonic() + 15
        while not browser.evaluate('document.querySelector("footer span")?.textContent.includes("Right-drag")'):
            error = browser.evaluate('document.querySelector("#error")?.textContent')
            assert not error and time.monotonic() < deadline, error or "shadow viewer did not initialize"
            time.sleep(0.05)
        lit_a, lit_b = expect(lambda a, b: min(a, b) > 90 and abs(a-b) < 8, "unshadowed floor")
        key("S", True)
        shaded = expect(lambda a, b: a < lit_a-60 and abs(b-lit_b) < 8, "opaque casts, cutout transmits")
        key("M", True)
        moved = expect(lambda a, b: abs(a-lit_a) < 8 and b < lit_b-60, "moved caster shadow")
        key("S", False)
        expect(lambda a, b: abs(a-lit_a) < 8 and abs(b-lit_b) < 8, "disabled shadows")
        assert browser.resource_urls == {page.resolve().as_uri()}, browser.resource_urls
        print(f"Receiver luminance before shadows {(lit_a, lit_b)}, with shadows {shaded}, after moving {moved}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
