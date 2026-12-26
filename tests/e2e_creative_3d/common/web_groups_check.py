"""Check named controls against the rendered surfaces, including offline and paused playback."""
import base64
from pathlib import Path
import sys
import time

from web_runtime_check import chrome
from png_inspect import decode_and_validate_png


def exercise(executable, page):
    with chrome(executable) as api:
        api.call("Page.enable")
        api.call("Network.enable")
        api.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
        api.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
        api.call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion","value":"reduce"}])
        api.call("Page.navigate", url=page.resolve().as_uri())
        visible = '[data-flint-visible="Housing"]'
        opacity = '[data-flint-opacity="Cover"]'

        def frames():
            api.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(done))))")
            assert not api.evaluate('document.querySelector("#error")?.textContent')

        def color():
            frames()
            reply = api.call("Page.captureScreenshot", format="png", clip={"x":193,"y":420,"width":4,"height":4,"scale":1})
            path = Path("center.png")
            path.write_bytes(base64.b64decode(reply["data"]))
            rgba = decode_and_validate_png(str(path))["rgba"]
            return tuple(sum(rgba[c::4])/16 for c in range(3))

        def fade(alpha):
            api.evaluate(f"""(()=>{{const el=document.querySelector('{opacity}');el.value={alpha};
                        el.dispatchEvent(new Event('input'));}})()""")

        end = time.monotonic()+20
        while time.monotonic()<end:
            frames()
            if api.evaluate(f"""!!document.querySelector('{opacity}')"""):
                if color()[0] > color()[2] + 15:
                    break
        else:
            raise AssertionError("Named cover and controls did not render")
        brass = color()
        click = f"""document.querySelector('{visible}').click()"""
        api.evaluate(click)
        core = color()
        assert core[2] > core[0]+15, (brass,core)
        fade(0.50)
        assert color() == core, "Changing a child's opacity revealed its hidden parent"
        api.evaluate(click)
        half = color()
        assert core[0]+5 < half[0] < brass[0]-5, (brass,half,core)
        fade(0)
        assert color() == core
        fade(1)
        assert color() == brass
        assert api.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert api.evaluate("document.querySelector('h1').getBoundingClientRect().bottom <= document.querySelector('.flint-group-controls').getBoundingClientRect().top")
        api.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=5)

        def view():
            frames()
            shot = api.call("Page.captureScreenshot", format="png",
                            clip={"x": 0, "y": 205, "width": 390, "height": 430, "scale": 0.35})
            path = Path("camera.png")
            path.write_bytes(base64.b64decode(shot["data"]))
            return decode_and_validate_png(str(path))["rgba"]

        def touch(kind, positions):
            api.call("Input.dispatchTouchEvent", type=kind,
                     touchPoints=[{"x":x,"y":y,"id":i} for i,(x,y) in enumerate(positions)])

        before = view()
        touch("touchStart", [(139,410),(239,410)])
        for delta in (8,16,25,40):
            touch("touchMove", [(139-delta,410),(239+delta,410)])
        touch("touchEnd", [])
        zoomed = view()
        touch("touchStart", [(180,420)])
        for delta in (18,32,58):
            touch("touchMove", [(180+delta,420+delta/4)])
        touch("touchEnd", [])
        orbited = view()
        for a,b in [(before,zoomed),(zoomed,orbited)]:
            assert sum(abs(x-y) for x,y in zip(a,b))/len(a) > 3, "Camera gesture did not change the rendered model"
        assert api.resource_urls == {page.resolve().as_uri()}, api.resource_urls


if __name__ == "__main__":
    for filename in sys.argv[2:]:
        exercise(sys.argv[1], Path(filename))
