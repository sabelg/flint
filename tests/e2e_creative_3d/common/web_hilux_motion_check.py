"""Keep the Hilux visible through fast touch orbits and extreme pinch gestures."""
import base64
from pathlib import Path
import sys
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def exercise(browser, page):
    with chrome(browser) as api:
        api.call("Page.enable")
        api.call("Page.addScriptToEvaluateOnNewDocument", source="""
            window.shadowPasses = 0;
            const proto = WebGL2RenderingContext.prototype, bind = proto.bindFramebuffer;
            proto.bindFramebuffer = function(target, fbo) {
                if (target === this.FRAMEBUFFER && fbo) window.shadowPasses++;
                return bind.call(this, target, fbo);
            };
        """)
        # Representative CSS viewport on a 1280 × 2856 Pixel 10 Pro display.
        api.call("Emulation.setDeviceMetricsOverride", width=412, height=919,
                 deviceScaleFactor=1280/412, mobile=True)
        api.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=5)
        api.call("Page.navigate", url=page.resolve().as_uri())
        deadline = time.monotonic() + 30
        while not api.evaluate('document.querySelector("#count")?.textContent'):
            if time.monotonic() > deadline:
                raise AssertionError("Hilux failed to load")
            time.sleep(.1)

        def touch(kind, *points):
            api.call("Input.dispatchTouchEvent", type=kind, touchPoints=[
                {"x": x, "y": y, "id": i} for i, (x, y) in enumerate(points)])

        def visible(label, restoring=False):
            api.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
            shot = api.call("Page.captureScreenshot", format="png", clip={
                "x": 30, "y": 286, "width": 330, "height": 288, "scale": .5})
            path = Path(label + ".png")
            path.write_bytes(base64.b64decode(shot["data"]))
            pixels = decode_and_validate_png(str(path))
            rgba, w = pixels["rgba"], pixels["width"]
            # Actual silhouettes and part details have edges. The workshop floor,
            # the clear color and the UI-free background alone have none here.
            edges = sum(max(abs(rgba[i+c]-rgba[i-4+c]) for c in range(3)) > 14
                        for i in range(4, len(rgba), 4) if i//4 % w)
            assert edges > 45, (label, edges)
            message = api.evaluate('document.querySelector("#error").textContent')
            assert message == ("Restoring the 3D view…" if restoring else ""), message
            return rgba

        visible("initial")
        assert api.evaluate("""(() => {
            const canvas = document.querySelector('canvas');
            const attrs = canvas.getContext('webgl2').getContextAttributes();
            return canvas.width === Math.round(canvas.clientWidth * 1.25)
                && !attrs.antialias && !attrs.preserveDrawingBuffer;
        })()"""), "Touch viewer requested excess framebuffer storage"
        passes = api.evaluate("window.shadowPasses")
        touch("touchStart", (90,435))
        for x in (290, 50, 330, 82, 274, 90):
            touch("touchMove", (x,435))
        touch("touchEnd")
        visible("rapid_orbit")
        assert api.evaluate("window.shadowPasses") == passes, "Static truck shadows redrawn on orbit"
        touch("touchStart", (195,650))
        touch("touchMove", (205,331))
        touch("touchEnd")
        visible("under_truck")
        touch("touchStart", (135,410), (246,410))
        touch("touchMove", (190,410), (197,410))
        touch("touchMove", (32,410), (358,410))
        touch("touchEnd")
        visible("pinch_underneath")
        touch("touchStart", (190,270))
        touch("touchMove", (330,640))
        touch("touchEnd")
        visible("back_above")
        api.evaluate("""document.querySelector('#drawer').click();
            const f=document.querySelector('#find');f.value='Engine coolant temperature sensor';
            f.dispatchEvent(new Event('input'));document.querySelector('#rows button').click();""")
        visible("isolated_sensor")
        touch("touchStart", (172,420), (216,420))
        touch("touchMove", (148,420), (245,420))
        touch("touchEnd")
        visible("zoom_sensor")
        assert api.evaluate("document.querySelector('#partname').textContent") == "Engine coolant temperature sensor"

        # Preserve the active case as well as camera and selection when GPU
        # resources are invalidated. The browser owns the context lifecycle.
        api.evaluate("""document.querySelector('#drawer').click();
            document.querySelector('#shopTab').click();
            document.querySelector('#dtc').value='P0118';
            document.querySelector('#caseLookup').requestSubmit();
            const cause=document.querySelector('#cause');cause.value='2';
            cause.dispatchEvent(new Event('change'));
            document.querySelector('#components button').click();""")
        reference = visible("before_reset")
        api.evaluate("""window.truckCanvas=document.querySelector('canvas');
            window.gl=truckCanvas.getContext('webgl2');
            window.loss=gl.getExtension('WEBGL_lose_context');
            if (!loss) throw Error('Context-loss extension required');
            window.resets=0;
            truckCanvas.addEventListener('webglcontextrestored',()=>resets++);""")
        time.sleep(.3)
        for attempt in range(2):
            api.evaluate("loss.loseContext()")
            deadline = time.monotonic() + 5
            while not api.evaluate("!!document.querySelector('canvas[data-captured]')"):
                if time.monotonic() > deadline:
                    raise AssertionError("Missing last-frame preview while GPU is unavailable")
                time.sleep(.05)
            visible("during_reset_" + str(attempt), restoring=True)
            api.evaluate("loss.restoreContext()")
            deadline = time.monotonic() + 12
            while not api.evaluate(f"resets === {attempt+1} && !document.querySelector('canvas[data-captured]')"):
                if time.monotonic() > deadline:
                    raise AssertionError("GPU resources did not recover")
                time.sleep(.05)
            recovered = visible("restored_" + str(attempt))
            assert sum(abs(a-b) for a,b in zip(reference,recovered))/len(reference) < 1
            assert api.evaluate("document.querySelector('#partname').textContent") == "Engine coolant temperature sensor"
            assert api.evaluate("document.querySelector('#signal').textContent") == "-40 °C"
            assert api.evaluate("gl.getError() === gl.NO_ERROR")
        touch("touchStart", (170,405))
        touch("touchMove", (300,510))
        touch("touchEnd")
        visible("orbit_after_recovery")

        # A shared engine-bay link should expose the installed engine on a phone.
        api.call("Page.navigate", url=page.resolve().as_uri() + "?view=engine")
        deadline = time.monotonic() + 30
        while not api.evaluate("""document.querySelector('[data-mode=bay]')?.getAttribute('aria-pressed') === 'true'"""):
            if time.monotonic() > deadline:
                raise AssertionError("Engine bay link failed to open")
            time.sleep(.1)
        visible("engine_bay")
        bounds = api.evaluate("document.querySelector('canvas').getBoundingClientRect().toJSON()")
        point = (bounds["x"] + .5 * bounds["width"], bounds["y"] + .48 * bounds["height"])
        touch("touchStart", point)
        touch("touchEnd")
        assert api.evaluate("document.querySelector('#partname').textContent") == "Cylinder head cover"
        api.evaluate("document.querySelector('[data-mode=solid]').click()")
        assert api.evaluate("document.querySelector('#partcard').hidden")
        api.evaluate("document.querySelector('[data-mode=bay]').click()")
        visible("reopened_engine_bay")



if __name__ == "__main__":
    exercise(sys.argv[1], Path(sys.argv[2]))
    print("Passed rapid orbit, pinch reversal, part zoom and two graphics resets with the active diagnostic preserved.")
