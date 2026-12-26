"""Exercise the end-user review, instance finish, save and reconstructed market."""
import functools
from pathlib import Path
import tempfile
import threading
from fern_shelf_browser import ROOT, _launch_chrome, _QuietHandler, ThreadingHTTPServer, tap, wait


def test(chrome, url, mobile):
    c = chrome
    c.call("Page.enable")
    c.call("Runtime.enable")
    c.call(
        "Emulation.setDeviceMetricsOverride",
        width=390 if mobile else 1200,
        height=844,
        deviceScaleFactor=1,
        mobile=mobile,
    )
    c.call("Emulation.setTouchEmulationEnabled", enabled=mobile)
    c.call("Page.navigate", url=url + "review.html")
    wait(c, "rows.rows.length===3 && roomImage.complete && roomImage.naturalWidth>0")
    assert c.evaluate("document.documentElement.scrollWidth<=innerWidth")
    c.evaluate("camera.value='mobile';camera.dispatchEvent(new Event('change'))")
    wait(
        c,
        "anchor.complete && anchor.naturalWidth===390 && revision.complete && revision.naturalWidth===390",
    )
    c.evaluate("photo.value='rebuilt';photo.dispatchEvent(new Event('change'))")
    wait(c, "roomImage.src.endsWith('reconstruction.webp') && roomImage.complete")
    c.call("Page.navigate", url=url + "index.html?example=polished")
    wait(c, "window.flintStall && !editor.disabled && finish.value==='polished-brass'")
    resource = "view.contentWindow.flintViewer.resources().editableMeshes"
    before = c.evaluate(resource)

    def snapshot():
        return c.evaluate("flintStall.layout().placements")

    original = snapshot()
    assert next(p for p in original if p["id"] == "lamp-01").get("finish") is None
    c.evaluate(
        "finishMaterial.value='glass';finishMaterial.dispatchEvent(new Event('change'));finish.value='frosted-glass';finish.dispatchEvent(new Event('change'))"
    )
    wait(
        c,
        "!editor.disabled && flintStall.layout().placements.some(p=>p.finishes?.glass==='frosted-glass' && p.finishes?.brass==='polished-brass')",
    )
    assert before == c.evaluate(resource)
    assert [p for p in snapshot() if p["id"] != "lantern-2"] == [
        p for p in original if p["id"] != "lantern-2"
    ]
    tap(c, "#undo", mobile)
    wait(c, "!editor.disabled && finish.value===''")
    assert snapshot() == original
    tap(c, "#redo", mobile)
    wait(c, "!editor.disabled && finish.value==='frosted-glass'")
    saved = snapshot()
    tap(c, "#save", mobile)
    wait(c, "!location.search && !editor.disabled")
    c.call("Page.reload")
    wait(
        c,
        "window.flintStall && !editor.disabled && flintStall.layout().placements.some(p=>p.finishes?.glass==='frosted-glass' && p.finishes?.brass==='polished-brass')",
    )
    assert snapshot() == saved
    c.call("Page.navigate", url=url + "market.html?example=herbarium")
    wait(c, "window.flintStall && !editor.disabled && visit.value==='herbarium'")
    assert len([p for p in snapshot() if p["surface"].startswith("herbarium/")]) == 3
    tap(c, "#save", mobile)
    c.call("Page.reload")
    wait(
        c,
        "window.flintStall && !editor.disabled && flintStall.layout().placements.some(p=>p.id==='crate-2')",
    )
    assert not c.exceptions, c.exceptions
    print(
        "PASS",
        "390px touch" if mobile else "desktop",
        "material comparison, independent editing, undo/redo, reopen and Herbarium",
        flush=True,
    )


if __name__ == "__main__":
    handler = functools.partial(_QuietHandler, directory=ROOT / "examples/art_gallery/fern-stall")
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), handler
    ) as server, tempfile.TemporaryDirectory() as tmp:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for mobile in (False, True):
            with _launch_chrome("/usr/bin/google-chrome", Path(tmp) / str(mobile)) as c:
                test(c, f"http://127.0.0.1:{server.server_port}/", mobile)
