"""Render a project's authored reference camera with or without its inventory."""
import base64
from functools import partial
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time

from PIL import Image

# Use the same software WebGL backend as Flint's verified browser captures.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/e2e_opaque/r1_r7_suite"))
from py_verify import _launch_chrome, _QuietHandler, ThreadingHTTPServer


def capture(scene, project, destination, dressed, aisle=False):
    handler = partial(_QuietHandler, directory=scene)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with _launch_chrome(os.environ.get("FLINT_CHROME_BIN", "/usr/bin/google-chrome"), Path(tmp)) as chrome:
                chrome.call("Page.enable")
                chrome.call("Runtime.enable")
                chrome.call("Emulation.setDeviceMetricsOverride", width=1024, height=720, deviceScaleFactor=1, mobile=False)
                url = f"http://127.0.0.1:{server.server_port}/"
                chrome.call("Page.navigate", url=url + project["environment"]["desktop"]["page"]+"?placementLights=1&flintBackend=webgl2")
                timeout = time.monotonic()+90
                while not chrome.evaluate("Boolean(window.flintViewer)"):
                    error = chrome.evaluate("document.querySelector('#error')?.textContent")
                    if error: raise RuntimeError(error)
                    if time.monotonic() > timeout:
                        raise RuntimeError("The source camera could not be opened")
                    time.sleep(.1)
                script = """async (project,dressed,aisle)=>{
                  const style=document.createElement('style');
                  style.textContent='body>h1,body>footer{display:none!important}';
                  document.head.append(style);
                  const {eye,target}=(aisle ? project.reference.aisle : project.reference).camera;
                  flintViewer.setView(eye,target);
                  if(dressed) for(const p of project.placements){
                    const a=project.assets.find(a=>a.id===p.asset);
                    const res=await fetch(a.mesh);
                    if(!res.ok)throw Error('Missing asset '+a.id);
                    const m=await flintViewer.loadModel(await res.arrayBuffer(),{name:p.id,position:p.position});
                    const half=p.yaw*Math.PI/360;
                    m.setOrientation(0,Math.sin(half),0,Math.cos(half));
                    const light=project.light;
                    if(light && p.asset===light.asset){
                      const origin=p.position.map((v,i)=>v+light.offset[i]);
                      flintViewer.addPlacementLight(...origin,...light.color,light.power,light.radius);
                    }
                    await m.detailReady;
                  }
                  if(dressed && project.light){
                    flintViewer.setPlacementContacts(project.placements.flatMap(p=>[...p.position,project.assets.find(a=>a.id===p.asset).footprint]));
                  }
                  await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
                }"""
                chrome.evaluate(f"({script})({json.dumps(project)}, {json.dumps(dressed)}, {json.dumps(aisle)})")
                frame = chrome.call("Page.captureScreenshot", format="png")
                if chrome.exceptions:
                    raise RuntimeError(str(chrome.exceptions))
                with Image.open(BytesIO(base64.b64decode(frame["data"]))) as image:
                    image.convert("RGB").save(destination, format="WEBP", quality=91)
    finally:
        server.shutdown()
        server.server_close()
