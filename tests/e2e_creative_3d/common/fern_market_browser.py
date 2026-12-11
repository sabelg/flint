"""Transfer stock across the market and restore a desktop snapshot on a fresh touch browser."""
import functools
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

from fern_shelf_browser import ROOT, _launch_chrome, _QuietHandler, ThreadingHTTPServer, tap, wait


def choose(c, control, value):
    c.evaluate(f"{{const e=document.getElementById({json.dumps(control)});e.value={json.dumps(value)};e.dispatchEvent(new Event('change'))}}")


def exercise(url, folder):
    state = "window.flintStall?.layout()"
    at = "flintStall.layout().placements.find(p=>p.id==='lamp-01').surface"
    origin = urlsplit(url)
    for mobile in (False, True):
        with _launch_chrome("/usr/bin/google-chrome", folder/("touch" if mobile else "desktop")) as c:
            c.call("Page.enable")
            c.call("Runtime.enable")
            c.call("Emulation.setDeviceMetricsOverride",width=390 if mobile else 1200,height=844 if mobile else 800,deviceScaleFactor=1,mobile=mobile)
            c.call("Emulation.setTouchEmulationEnabled",enabled=mobile)
            c.call("Page.navigate",url=shared if mobile else url)
            wait(c, f"{state} && !editor.disabled")
            def layout():
                return c.evaluate("flintStall.layout()")
            if mobile:
                assert layout()==saved
                assert c.evaluate("document.getElementById('status').textContent")=="Opened shared market."
                tap(c,"#save",True)
                wait(c,"!location.hash && document.getElementById('status').textContent.includes('Saved')")
                c.call("Page.reload")
                wait(c,f"{state} && !editor.disabled && {at}==='brass-factors/shelf'")
                assert layout()==saved
                choose(c,"stock","lamp-01")
                choose(c,"destination","fern-nursery")
                tap(c,"#transfer",True)
                wait(c,at+"==='fern-nursery/shelf' && !editor.disabled")
                tap(c,"#reopen",True)
                wait(c,at+"==='brass-factors/shelf' && !editor.disabled")
                assert layout()==saved
                assert c.evaluate("document.documentElement.scrollWidth<=innerWidth")
                # Existing browser saves from the individual editor seed the new market once.
                c.call("Page.navigate",url=url.rsplit("/",1)[0]+"/?example=shelf")
                wait(c,"window.flintStall && !editor.disabled && flintStall.layout().placements.length===4")
                tap(c,"#save",True)
                wait(c,"document.getElementById('status').textContent.includes('Saved')")
                seed_save=c.evaluate("localStorage.getItem('flint:layout:fern-exchange-seed-stall:v1')")
                c.evaluate("localStorage.removeItem('flint:layout:fern-exchange-market:v1')")
                c.call("Page.navigate",url=url)
                wait(c,f"{state} && !editor.disabled && flintStall.layout().placements.length===15")
                assert c.evaluate("flintStall.layout().placements.some(p=>p.id==='lantern-2' && p.surface==='seed-merchant/shelf')")
                assert seed_save==c.evaluate("localStorage.getItem('flint:layout:fern-exchange-seed-stall:v1')")
                print("Fresh mobile session opened desktop link and restored all transforms after save, reload, transfer and reopen.",flush=True)
            else:
                baseline=layout()
                assert len(baseline["placements"])==14
                assert len({p["surface"].split("/")[0] for p in baseline["placements"]})==12
                # Drag the original lamp across the gap between adjacent counters.
                c.evaluate("view.contentWindow.flintViewer.setView([2.6,4.3,1.3],[2.6,1.05,-3.4])")
                wait(c,"Math.abs(view.contentWindow.flintViewer.rayAt(.5,.5)[0]-2.6)<.02")
                def point(x,y,z):
                    return c.evaluate(f"""(()=>{{const f=view.contentWindow.flintViewer;
                        const [u,v]=f.projectPoint({x},{y},{z}),r=view.getBoundingClientRect();
                        return [r.x+r.width*u,r.y+r.height*v]}})()""")
                sx,sy=point(.96,1.25,-3.44)
                ex,ey=point(4.12,1.03,-3.40)
                c.call("Input.dispatchMouseEvent",type="mousePressed",x=sx,y=sy,button="left",clickCount=1)
                for step in range(1,7):
                    c.call("Input.dispatchMouseEvent",type="mouseMoved",x=sx+(ex-sx)*step/6,y=sy+(ey-sy)*step/6,buttons=1)
                c.call("Input.dispatchMouseEvent",type="mouseReleased",x=ex,y=ey,button="left")
                wait(c,at+"==='herbarium/counter'")
                tap(c,"#undo",False)
                wait(c,at+"==='seed-merchant/counter' && !editor.disabled")
                choose(c,"stock","lamp-01")
                choose(c,"surface","shelf")
                wait(c,at+"==='seed-merchant/shelf' && !editor.disabled")
                choose(c,"destination","brass-factors")
                tap(c,"#transfer",False)
                wait(c,at+"==='brass-factors/shelf' && !editor.disabled")
                assert len(layout()["placements"])==14
                tap(c,"#undo",False);wait(c,at+"==='seed-merchant/shelf' && !editor.disabled")
                tap(c,"#redo",False);wait(c,at+"==='brass-factors/shelf' && !editor.disabled")
                tap(c,"#duplicate",False);wait(c,state+".placements.length===15 && !editor.disabled")
                c.evaluate("angle.value=43;angle.dispatchEvent(new Event('input'))")
                saved=layout()
                assert saved["placements"][-1]["surface"]=="brass-factors/shelf" and saved["placements"][-1]["yaw"]==43
                tap(c,"#save",False)
                wait(c,"document.getElementById('status').textContent.includes('Saved')")
                c.call("Browser.grantPermissions",origin=f"{origin.scheme}://{origin.netloc}",permissions=["clipboardReadWrite","clipboardSanitizedWrite"])
                tap(c,"#share",False)
                wait(c,"document.getElementById('status').textContent.includes('copied')")
                shared=c.evaluate("navigator.clipboard.readText()")
                assert shared.startswith(url+"#market=")
                c.call("Browser.setDownloadBehavior",behavior="allow",downloadPath=str(folder))
                tap(c,"#download",False)
                path=folder/"fern-exchange-market.json"
                for _ in range(100):
                    if path.is_file():break
                    time.sleep(.1)
                assert json.loads(path.read_text())==saved
                c.evaluate("document.querySelector('#assistant').open=true;instruction.value='Move the lantern to the Gear Merchant floor';plan.click()")
                wait(c,"!reviewPlan.hidden")
                assert layout()==saved
                tap(c,"#apply",False)
                wait(c,"flintStall.layout().placements.some(p=>p.surface==='gear-merchant/floor') && !editor.disabled")
                nodes=c.call("DOM.getDocument")["root"]["nodeId"]
                upload=c.call("DOM.querySelector",nodeId=nodes,selector="#upload")["nodeId"]
                c.call("DOM.setFileInputFiles",nodeId=upload,files=[str(path)])
                wait(c,"document.getElementById('status').textContent.includes('Opened layout file')")
                assert layout()==saved
                c.evaluate("comparison.open=true;camera.value='aisle';camera.dispatchEvent(new Event('change'))")
                wait(c,"!overlay.hidden && overlay.complete && overlay.naturalWidth===1024")
                assert c.evaluate("overlay.src.endsWith('market-aisle.webp')")
                print("All twelve stalls, transfer, undo/redo, duplicate, instruction preview, reference, JSON and share passed.",flush=True)
            assert not c.exceptions,c.exceptions


if __name__=="__main__":
    handler=functools.partial(_QuietHandler,directory=ROOT/"examples/art_gallery/fern-stall")
    with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                exercise(sys.argv[1] if len(sys.argv)>1 else f"http://127.0.0.1:{server.server_port}/market.html",Path(folder))
        finally:
            server.shutdown()
