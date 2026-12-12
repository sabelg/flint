"""Verify the full Fern furnishing brief, shared geometry, and mobile file handoff."""
import argparse
import base64
import functools
import json
from pathlib import Path
import tempfile
import threading
import time

from fern_shelf_browser import ROOT, _launch_chrome, _QuietHandler, ThreadingHTTPServer, wait, tap


def exercise(url, tmp, screenshot):
    exported = tmp/"fern-exchange-seed-stall.json"
    layout = "flintStall.layout()"
    resources = "view.contentWindow.flintViewer.resources()"
    for mobile in [False,True]:
        with _launch_chrome("/usr/bin/google-chrome",tmp/("mobile" if mobile else "desktop")) as c:
            c.call("Page.enable")
            c.call("Runtime.enable")
            c.call("Emulation.setDeviceMetricsOverride",width=390 if mobile else 1280,height=844 if mobile else 820,
                   deviceScaleFactor=1,mobile=mobile)
            c.call("Emulation.setTouchEmulationEnabled",enabled=mobile)
            c.call("Page.navigate",url=url)
            wait(c,"window.flintStall && !editor.disabled")
            base = c.evaluate(resources)
            if mobile:
                doc=c.call("DOM.getDocument")["root"]["nodeId"]
                field=c.call("DOM.querySelector",nodeId=doc,selector="#upload")["nodeId"]
                c.call("DOM.setFileInputFiles",nodeId=field,files=[str(exported)])
                wait(c,layout+".placements.length===5 && !editor.disabled")
                assert c.evaluate(layout)==json.loads(exported.read_text())
                tap(c,"#save",True)
                c.call("Page.reload")
                wait(c,"window.flintStall && !editor.disabled && "+layout+".placements.length===5")
                tap(c,"#reopen",True)
                wait(c,"document.querySelector('#status').textContent.includes('Reopened')")
            else:
                c.evaluate("document.querySelector('#assistant').open=true")
                tap(c,"#plan",False)
                wait(c,"!reviewPlan.hidden && "+resources+".modelInstances===5")
                assert c.evaluate(layout+".placements.length")==3
                assert c.evaluate(resources+".editableMeshes")==base["editableMeshes"]+1
                tap(c,"#apply",False)
                wait(c,"!editor.disabled && "+layout+".placements.length===5")
                placed=c.evaluate(layout)["placements"]
                lamps=[p for p in placed if p["asset"]=="lantern"]
                assert len(lamps)==2 and all(p["surface"]=="shelf" for p in lamps)
                assert next(p for p in placed if p["asset"]=="crate")["surface"]=="under-counter"
                tap(c,"#undo",False)
                wait(c,"!editor.disabled && "+resources+".modelInstances===3")
                tap(c,"#redo",False)
                wait(c,"!editor.disabled && "+resources+".modelInstances===5")
                tap(c,"[data-id='lantern-2']",False)
                c.evaluate("across.value=1.1;across.dispatchEvent(new Event('input'));across.dispatchEvent(new Event('change'))")
                after=c.evaluate(layout)["placements"]
                assert [p for p in after if p["id"]!="lantern-2"]==[p for p in placed if p["id"]!="lantern-2"]
                assert next(p for p in after if p["id"]=="lantern-2")["position"][0]==1.1
                tap(c,"#save",False)
                tap(c,"#reopen",False)
                c.call("Browser.setDownloadBehavior",behavior="allow",downloadPath=str(tmp))
                tap(c,"#download",False)
                for _ in range(100):
                    if exported.exists():break
                    time.sleep(.1)
                assert json.loads(exported.read_text())==c.evaluate(layout)
                if screenshot:
                    c.evaluate("document.querySelector('#assistant').open=false;scrollTo(0,0)")
                    screenshot.write_bytes(base64.b64decode(c.call("Page.captureScreenshot",format="png")["data"]))
            tap(c,"#walk",mobile)
            for _ in range(6):
                tap(c,"#right",mobile)
                assert c.evaluate("document.querySelector('#status').textContent")=="Walking the aisle."
            assert not c.exceptions,c.exceptions
            print("PASS", "390px touch, independent import and reopen" if mobile else "desktop plan, GPU sharing, undo/redo, move and export",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--screenshot",type=Path)
    args=parser.parse_args()
    handler=functools.partial(_QuietHandler,directory=str(ROOT/"examples/art_gallery/fern-stall"))
    with ThreadingHTTPServer(("127.0.0.1",0),handler) as server,tempfile.TemporaryDirectory() as tmp:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        exercise(f"http://127.0.0.1:{server.server_port}/",Path(tmp),args.screenshot)
