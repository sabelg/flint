"""Compare a real 10,000-member Stage3D export in software WebGL2."""
import base64
from pathlib import Path
import sys
import time

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


def frame(api, mode):
    api.evaluate(f"setGridMode('{mode}'); new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    return api.evaluate("document.querySelector('canvas').flintStats")


def pixels(api):
    png = Path("grid.png")
    png.write_bytes(base64.b64decode(api.call("Page.captureScreenshot", format="png")["data"]))
    return decode_and_validate_png(str(png))["rgba"]


def pick(api, i):
    u = .5 - (i % 100 - 49.5)/104
    v = .5 - (i // 100 - 49.5)/104
    return api.evaluate(f"window.flintViewer.pickAt({u},{v})?.handle ?? -1")


def check(api, page):
    api.call("Page.enable")
    api.call("Emulation.setDeviceMetricsOverride", width=512, height=512, deviceScaleFactor=1, mobile=False)
    api.call("Page.navigate", url=page.resolve().as_uri())
    deadline = time.monotonic()+25
    while not api.evaluate("Boolean(window.flintViewer)") and time.monotonic()<deadline:
        time.sleep(.1)
    stats = frame(api, "batched")
    assert stats["drawCalls"] == stats["batches"] == 1 and stats["instances"] == 10000, stats
    assert stats["culled"] == 0 and stats["triangles"] == 120000, stats
    reference = pixels(api)
    separate = frame(api, "reference")
    # The reference pass binds the same material maps and detail texture once.
    assert separate["drawCalls"] == 10000, separate
    assert separate["textureBinds"] == stats["textureBinds"] == 5, (stats, separate)
    assert pixels(api) == reference, "Batched and individual draws differ"
    assert pick(api, 5050) == 5050 and pick(api, 5051) == 5051
    assert frame(api, "tint")["drawCalls"] == 3
    assert pixels(api) != reference and pick(api, 5050) == 5050
    assert frame(api, "move")["culled"] == 1
    assert pick(api, 5050) == -1 and pick(api, 5051) == 5051
    assert frame(api, "hide")["considered"] == 9999 and pick(api, 5050) == -1
    assert frame(api, "batched")["instances"] == 10000
    api.evaluate("""new Promise(done => {
      const canvas = document.querySelector("canvas"), gl = canvas.getContext("webgl2");
      const ext = gl.getExtension("WEBGL_lose_context");
      canvas.addEventListener("webglcontextlost", () => setTimeout(() => ext.restoreContext(), 60), {once:true});
      canvas.addEventListener("webglcontextrestored", done, {once:true});
      ext.loseContext();
    })""")
    stats = frame(api, "batched")
    assert stats["contextLosses"] == 1 and stats["instances"] == 10000, stats
    assert pixels(api) == reference
    print("10,000 visible boxes: 10,000 → 1 draw, 120,000 triangles, identical pixels; "
          "member picking, tint, movement, hiding and context recovery passed.")


if __name__ == "__main__":
    with chrome(sys.argv[1]) as api:
        check(api, Path(sys.argv[2]))
