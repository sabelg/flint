"""Exercise an initially empty Flint scene through the exported page's real inputs."""
import base64
from pathlib import Path
import sys
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def verify(page, executable, texture=False):
    with chrome(executable) as browser:
        browser.call("Page.enable")
        browser.call("Network.enable")
        browser.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
        browser.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
        browser.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
        browser.call("Page.navigate", url=page.resolve().as_uri())

        def sample(y, channel):
            stop = time.monotonic() + 12
            while time.monotonic() < stop:
                error = browser.evaluate('document.querySelector("#error")?.textContent')
                assert not error, error
                image = browser.call("Page.captureScreenshot", format="png",
                                     clip={"x": 320, "y": y, "width": 1, "height": 1, "scale": 1})
                Path("sample.png").write_bytes(base64.b64decode(image["data"]))
                rgb = decode_and_validate_png("sample.png")["rgba"][:3]
                if channel is None and max(rgb) < 20:
                    return
                if channel is not None and rgb[channel] > max(55, max(rgb[i] for i in range(3) if i != channel) + 30):
                    return
                time.sleep(0.05)
            raise AssertionError(f"pixel at y={y} expected channel {channel}, saw {tuple(rgb)}")

        def key(letter, down):
            browser.call("Input.dispatchKeyEvent", type="keyDown" if down else "keyUp",
                         key=letter.lower(), code="Key" + letter, windowsVirtualKeyCode=ord(letter))

        if texture:
            sample(180, 0)   # Sample the red half of the copied texture.
            key("U", True)
            sample(180, 2)   # Move each UV to the blue half.
            key("C", True)
            sample(180, None)
            key("C", False)
            sample(180, 2)
            assert browser.resource_urls == {page.resolve().as_uri()}, browser.resource_urls
            return

        sample(180, 0)       # New mesh lit by a new red point light.
        sample(134, 0)
        key("G", True)
        sample(134, None)    # Move two vertices inwards; uncover the background.
        sample(180, 0)
        key("G", False)
        sample(134, 0)
        key("L", True)
        sample(180, 2)       # Same mesh and light, now illuminated blue.
        key("L", False)
        key("E", True)
        sample(180, 1)       # Extinguished light; green material emission.
        assert browser.evaluate(Path(__file__).with_name("web_geometry_check.js").read_text())
        assert browser.resource_urls == {page.resolve().as_uri()}, browser.resource_urls


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2], "--texture" in sys.argv[3:])
