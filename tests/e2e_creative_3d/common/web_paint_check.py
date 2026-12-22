"""Check brush strokes on two exported draws sharing an authored albedo map."""
import base64
from pathlib import Path
import sys
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def check(page, executable):
    with chrome(executable) as browser:
        browser.call("Page.enable")
        browser.call("Network.enable")
        browser.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
        browser.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
        browser.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
        uri = page.resolve().as_uri()
        browser.call("Page.navigate", url=uri)

        def expect(left, right):
            end = time.monotonic() + 12
            while time.monotonic() < end:
                error = browser.evaluate('document.querySelector("#error")?.textContent')
                assert not error, error
                clip = {"x": 230, "y": 180, "width": 181, "height": 1, "scale": 1}
                shot = browser.call("Page.captureScreenshot", format="png", clip=clip)
                Path("pair.png").write_bytes(base64.b64decode(shot["data"]))
                pixels = decode_and_validate_png("pair.png")["rgba"]
                swatches = (pixels[:3], pixels[-4:-1])

                def color(rgb):
                    if min(rgb) > 110 and max(rgb) - min(rgb) < 35:
                        return "white"
                    index = rgb.index(max(rgb))
                    if rgb[index] > 75 and all(rgb[index] > rgb[i] + 25 for i in range(3) if i != index):
                        return ("red", "green", "blue")[index]
                    return "mixed"

                if tuple(map(color, swatches)) == (left, right):
                    return
                time.sleep(0.06)
            raise AssertionError(f"expected {left}, {right}; got {swatches}")

        def key(letter, down):
            browser.call("Input.dispatchKeyEvent", type="keyDown" if down else "keyUp",
                         key=letter.lower(), code="Key" + letter, windowsVirtualKeyCode=ord(letter))

        expect("green", "green")
        for letter, left, right in (("B", "blue", "green"), ("R", "red", "green"), ("F", "blue", "green"),
                                    ("N", "red", "red"), ("X", "white", "white")):
            key(letter, True)
            expect(left, right)
            key(letter, False)
        assert browser.evaluate(Path(__file__).with_name("web_texture_storage_check.js").read_text())
        assert browser.resource_urls == {uri}, browser.resource_urls


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
