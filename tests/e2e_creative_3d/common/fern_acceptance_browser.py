"""Exercise marked regions, repair preview and undo, independent lamps, and scene persistence."""
import functools
from pathlib import Path
import tempfile
import threading

from fern_shelf_browser import ROOT, _launch_chrome, _QuietHandler, ThreadingHTTPServer, tap, wait


def exercise(c, url, mobile):
    c.call("Page.enable")
    c.call("Runtime.enable")
    c.call(
        "Emulation.setDeviceMetricsOverride",
        width=390 if mobile else 1280,
        height=844,
        deviceScaleFactor=1,
        mobile=mobile,
    )
    c.call("Emulation.setTouchEmulationEnabled", enabled=mobile)
    c.call("Page.navigate", url=url + "review.html")
    wait(
        c,
        "partResult.textContent.includes('cage · Fail') && heldResult.textContent.includes('Pass')",
    )
    drag = c.evaluate(
        """(()=>{mark.scrollIntoView({block:'center',behavior:'instant'});const r=mark.getBoundingClientRect();
      return [[r.x+r.width*.06,r.y+r.height*.06],[r.x+r.width*.16,r.y+r.height*.16]]})()"""
    )
    (x, y), (end_x, end_y) = drag
    if mobile:
        for event, points in (
            ("touchStart", [dict(x=x, y=y)]),
            ("touchMove", [dict(x=end_x, y=end_y)]),
            ("touchEnd", []),
        ):
            c.call("Input.dispatchTouchEvent", type=event, touchPoints=points)
    else:
        for event, px, py, buttons in (
            ("mousePressed", x, y, 1),
            ("mouseMoved", end_x, end_y, 1),
            ("mouseReleased", end_x, end_y, 0),
        ):
            c.call(
                "Input.dispatchMouseEvent", type=event, button="left", buttons=buttons, x=px, y=py
            )
    wait(c, "partResult.textContent.includes('cage · Pass')")
    c.evaluate(
        "repairState.value='after';repairState.dispatchEvent(new Event('change'));holdout.value='depth-error';holdout.dispatchEvent(new Event('change'));rig.value='sweep';rig.dispatchEvent(new Event('change'))"
    )
    wait(
        c,
        "partResult.textContent.includes('cage · Pass') && heldResult.textContent.includes('12.5 px') && sweepFrame.complete && sweepFrame.naturalWidth>0",
    )
    c.call("Page.navigate", url=url + "index.html?example=repair")
    wait(c, "window.flintStall && !editor.disabled && !repairRail.hidden")
    state = "flintStall.layout().placements"
    c.evaluate(
        "finishMaterial.value='brass';finishMaterial.dispatchEvent(new Event('change'));finish.value='polished-brass';finish.dispatchEvent(new Event('change'))"
    )
    wait(c, "!editor.disabled && JSON.stringify(flintStall.layout()).includes('polished-brass')")
    initial = c.evaluate(state)

    def measure():
        return c.evaluate("view.contentWindow.flintViewer.resources().editableTriangles")

    initial_triangles = measure()
    tap(c, "#repairRail", mobile)
    wait(c, "!reviewPlan.hidden && editor.disabled")
    assert measure() == initial_triangles + 32
    assert c.evaluate(state) == initial
    tap(c, "#before", mobile)
    wait(c, "document.querySelector('#before').textContent==='Show after'")
    assert measure() == initial_triangles
    tap(c, "#apply", mobile)
    wait(c, "!editor.disabled && repairRail.hidden")
    finished = c.evaluate(state)
    assert measure() == initial_triangles + 32
    for old, new in zip(initial, finished):
        if old["id"] == "lantern-2":
            assert new == {**old, "revision": "restored-rail"}
        else:
            assert new == old
    tap(c, "#undo", mobile)
    wait(c, "!editor.disabled && !repairRail.hidden")
    assert c.evaluate(state) == initial
    tap(c, "#redo", mobile)
    wait(c, "!editor.disabled && repairRail.hidden")
    tap(c, "#save", mobile)
    wait(c, "!location.search")
    c.call("Page.reload")
    wait(
        c,
        "window.flintStall && !editor.disabled && flintStall.layout().placements.some(p=>p.revision==='restored-rail')",
    )
    assert c.evaluate(state) == finished
    assert not c.exceptions, c.exceptions
    print(
        "PASS",
        "touch" if mobile else "desktop",
        "rail proposal, geometry counts, control prop, undo/redo, save and reopen",
        flush=True,
    )


if __name__ == "__main__":
    handler = functools.partial(_QuietHandler, directory=ROOT / "examples/art_gallery/fern-stall")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, tempfile.TemporaryDirectory(
        ignore_cleanup_errors=True
    ) as tmp:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for mobile in (False, True):
            with _launch_chrome("/usr/bin/google-chrome", Path(tmp) / str(mobile)) as c:
                exercise(c, f"http://127.0.0.1:{server.server_port}/", mobile)
