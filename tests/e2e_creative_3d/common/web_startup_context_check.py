"""Lose and restore a WebGL context while the real sketch's Wasm is starting."""
import argparse
import base64
import os
from pathlib import Path
import tempfile
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def wait_for(api, expression):
    deadline = time.monotonic() + 10
    while not api.evaluate(expression):
        if time.monotonic() >= deadline:
            message = api.evaluate("document.querySelector('#error')?.textContent")
            raise AssertionError(f"{expression}: {message}")
        time.sleep(.03)


def verify(page, browser):
    with chrome(browser) as api:
        api.call("Page.enable")
        api.call("Emulation.setDeviceMetricsOverride", width=640, height=400, deviceScaleFactor=1, mobile=False)
        api.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "reduce"}])
        api.call("Page.addScriptToEvaluateOnNewDocument", source="""
          const instantiate = WebAssembly.instantiate.bind(WebAssembly);
          WebAssembly.instantiate = async (...args) => {
            const result = await instantiate(...args);
            await new Promise(resolve => window.startGuest = resolve);
            return result;
          };
        """)

        def load():
            api.call("Page.navigate", url=page.as_uri())
            wait_for(api, "typeof window.startGuest === 'function'")

        def frame():
            wait_for(api, "!!window.flintViewer && document.querySelector('canvas').flintStats.drawCalls>0")
            assert not api.evaluate("document.querySelector('#error').textContent")
            api.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
            raw = api.call("Page.captureScreenshot", format="png", clip={"x": 100, "y": 125, "width": 440, "height": 110, "scale": 1})
            path = Path("frame.png")
            path.write_bytes(base64.b64decode(raw["data"]))
            return decode_and_validate_png(str(path))["rgba"]

        load()
        api.evaluate("startGuest()")
        expected = frame()
        assert len(set(expected)) > 64, "Reference crop must include shaded artwork"
        for restore_early in (True, False):
            load()
            api.evaluate("""
                const canvas = document.querySelector('canvas');
                window.loss = canvas.getContext('webgl2').getExtension('WEBGL_lose_context');
                canvas.addEventListener('webglcontextlost',event=>{
                  queueMicrotask(()=>window.handledLoss = event.defaultPrevented);
                }, {once:true});
                canvas.addEventListener('webglcontextrestored',()=>window.restored = true, {once:true});
                loss.loseContext();
            """)
            wait_for(api, "typeof window.handledLoss === 'boolean'")
            assert api.evaluate("handledLoss"), "GPU loss during Wasm loading made the context permanently unavailable"
            if restore_early:
                api.evaluate("loss.restoreContext()")
                wait_for(api, "window.restored")
                api.evaluate("startGuest()")
            else:
                api.evaluate("startGuest()")
                wait_for(api, "!!document.querySelector('canvas').flintStats")
                assert not api.evaluate("!!window.flintViewer")
                api.evaluate("loss.restoreContext()")
            assert frame() == expected, "Recovered pixels differ from the initial workbench frame"
            assert api.evaluate("document.querySelector('canvas').flintStats.contextLosses") == 1
    print("Wasm boot recovered matching scene pixels when graphics returned before and after the guest initialized.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path, help="Offline Work Light sketch export")
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    target = args.page.resolve()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        verify(target, args.browser)
