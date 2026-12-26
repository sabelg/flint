"""Exercise the shelf milestone and transfer a real downloaded layout to an isolated mobile browser."""
import functools
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/e2e_opaque/r1_r7_suite"))
from py_verify import _launch_chrome, _QuietHandler, ThreadingHTTPServer

def wait(browser, condition):
    end = time.monotonic() + 90
    while time.monotonic() < end:
        if browser.evaluate(condition):
            return
        time.sleep(.12)
    raise AssertionError((condition, browser.evaluate("document.getElementById('status')?.textContent"),browser.exceptions))

def tap(browser, selector, mobile):
    point = browser.evaluate("""(sel=>{const e=document.querySelector(sel);e.scrollIntoView({block:'center'});
        const r=e.getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]})(%s)""" % json.dumps(selector))
    x,y = point
    if mobile:
        browser.call("Input.dispatchTouchEvent", type="touchStart", touchPoints=[{"x":x,"y":y}])
        browser.call("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
    else:
        browser.call("Input.dispatchMouseEvent", type="mousePressed", button="left", clickCount=1,x=x,y=y)
        browser.call("Input.dispatchMouseEvent", type="mouseReleased",button="left",clickCount=1,x=x,y=y)

def run(url, tmp):
    saved = tmp / "fern-exchange-seed-stall.json"
    layout = "flintStall.layout().placements"
    shelf = layout + ".some(p=>p.id==='lantern-2'&&p.surface==='shelf'&&p.position[1]===2)"
    for mobile in [False,True]:
        with _launch_chrome("/usr/bin/google-chrome", tmp/("mobile" if mobile else "desktop")) as c:
            c.call("Page.enable");c.call("Runtime.enable")
            c.call("Emulation.setDeviceMetricsOverride",width=390 if mobile else 1200,height=844 if mobile else 800,deviceScaleFactor=1,mobile=mobile)
            c.call("Emulation.setTouchEmulationEnabled",enabled=mobile)
            c.call("Page.navigate",url=url)
            wait(c,"document.getElementById('editor')?.disabled===false")
            tap(c,"[data-id='lamp-01']",mobile);tap(c,"#duplicate",mobile)
            wait(c,layout+".length===4 && !editor.disabled")
            c.evaluate("surface.value='shelf';surface.dispatchEvent(new Event('change'))")
            wait(c,shelf+" && !editor.disabled")
            tap(c,"#undo",mobile)
            wait(c,"!editor.disabled && !"+shelf)
            assert c.evaluate(layout+".length") == 4
            tap(c,"#undo",mobile);wait(c,layout+".length===3 && !editor.disabled")
            tap(c,"#redo",mobile);wait(c,layout+".length===4 && !editor.disabled")
            tap(c,"#redo",mobile);wait(c,shelf+" && !editor.disabled")
            tap(c,"#save",mobile)
            wait(c,"document.querySelector('#status').textContent.includes('Saved')")
            c.call("Page.reload")
            wait(c,"window.flintStall && !editor.disabled && "+shelf)
            # Surface, rotation, relative position and IDs must survive the trip.
            if not mobile:
                c.call("Browser.setDownloadBehavior",behavior="allow",downloadPath=str(tmp))
                tap(c,"#download",False)
                for _ in range(100):
                    if saved.exists():break
                    time.sleep(.1)
                assert json.loads(saved.read_text()) == c.evaluate("flintStall.layout()")
            else:
                c.evaluate("localStorage.clear()");c.call("Page.reload")
                wait(c,"window.flintStall && !editor.disabled && "+layout+".length===3")
                doc=c.call("DOM.getDocument")["root"]["nodeId"]
                field=c.call("DOM.querySelector",nodeId=doc,selector="#upload")["nodeId"]
                c.call("DOM.setFileInputFiles",nodeId=field,files=[str(saved)])
                wait(c,shelf+" && !editor.disabled")
                assert c.evaluate("flintStall.layout()") == json.loads(saved.read_text())
                tap(c,"#save",True);tap(c,"#reopen",True)
                wait(c,"document.querySelector('#status').textContent.includes('Reopened') && "+shelf)
            # Preview has an actual additional mesh and does not modify saved placements.
            c.evaluate("document.getElementById('assistant').open=true;instruction.value='Duplicate the lantern on the upper shelf';plan.click()")
            wait(c,"!reviewPlan.hidden && view.contentWindow.flintViewer.resources().modelInstances===5")
            assert c.evaluate(layout+".length") == 4
            tap(c,"#before",mobile);wait(c,"view.contentWindow.flintViewer.resources().modelInstances===4")
            tap(c,"#apply",mobile);wait(c,layout+".length===5 && !editor.disabled")
            tap(c,"#undo",mobile);wait(c,layout+".length===4 && !editor.disabled")
            c.evaluate("document.getElementById('comparison').open=true;camera.value='aisle';camera.dispatchEvent(new Event('change'))")
            wait(c,"!overlay.hidden && overlay.complete && overlay.naturalWidth===1024")
            assert c.evaluate("overlay.src.endsWith('aisle-reference.webp')")
            ratio=c.evaluate("view.clientWidth/view.clientHeight")
            assert abs(ratio-1024/720)<.02
            c.evaluate("coverage.click()")
            wait(c,"!coverageMap.hidden && overlay.hidden")
            c.evaluate("view.scrollIntoView({block:'center'});view.contentWindow.flintViewer.setView([1.5,1.2,-1.5],[0,.5,0])")
            wait(c,"coverageMap.getContext('2d').getImageData(0,0,coverageMap.width,coverageMap.height).data.some((v,i)=>i%4===3 && v>0)")
            c.evaluate("coverage.click();sourceView.click();document.querySelector('[data-id=seeds-01]').click();surface.value='floor';surface.dispatchEvent(new Event('change'))")
            wait(c,layout+".some(p=>p.id==='seeds-01' && p.surface==='floor' && p.position[1]===0)")
            tap(c,"#undo",mobile)
            wait(c,layout+".find(p=>p.id==='seeds-01').surface==='counter' && !editor.disabled")
            c.evaluate("instruction.value='Put the lantern beside the fern and leave the middle clear';plan.click()")
            wait(c,"!reviewPlan.hidden && !apply.disabled")
            tap(c,"#apply",mobile)
            wait(c,"!editor.disabled && flintStall.layout().placements.filter(p=>p.surface==='counter').every(p=>Math.abs(p.position[0])>=.46)")
            tap(c,"#undo",mobile)
            wait(c,"!editor.disabled && "+shelf)
            c.call("Page.navigate",url=url.rstrip("/")+"/?example=shelf")
            wait(c,"window.flintStall && !editor.disabled && "+shelf+" && !undo.disabled")
            tap(c,"#undo",mobile);wait(c,layout+".length===3 && !editor.disabled")
            tap(c,"#redo",mobile);wait(c,shelf+" && !editor.disabled")
            assert not c.exceptions,c.exceptions
            print(("Mobile touch" if mobile else "Desktop"),"duplicate, shelf snap, two undo/redo steps, reopen, preview and reference passed",flush=True)

if __name__=="__main__":
    handler=functools.partial(_QuietHandler,directory=ROOT/"examples/art_gallery/fern-stall")
    server=ThreadingHTTPServer(("127.0.0.1",0),handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            run(sys.argv[1] if len(sys.argv)>1 else f"http://127.0.0.1:{server.server_port}/",Path(tmp))
    finally:server.shutdown();server.server_close()
