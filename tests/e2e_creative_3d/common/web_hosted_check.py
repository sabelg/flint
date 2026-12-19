"""Exercise hosted delivery, embed lifecycle and optional WebGPU on the real farm."""
import argparse
import base64
import contextlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import tempfile
from threading import Event, Thread
import time

from web_runtime_check import chrome


def wait_for(api, expression):
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        result = api.evaluate(expression)
        if result:
            return result
        time.sleep(.1)
    raise AssertionError(f"Timed out waiting for {expression}")


class GalleryHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith(".deflate"):
            self.server.allow_detail.wait(45)
        super().do_GET()

    def log_message(self, *args):
        pass


def exercise(api, server, require_gpu):
    url = f"http://127.0.0.1:{server.server_port}/embed.html"
    api.call("Page.enable")
    # Save the actual device for the device-loss regression. Only the test host
    # instruments this method. The viewer still selects and initializes its adapter.
    api.call("Page.addScriptToEvaluateOnNewDocument", source="""
      if (globalThis.GPUAdapter) {
        const request=GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice=async function(...args) {
          const d=await request.apply(this,args); window.testGpuDevice=d; return d;
        };
      }""")
    api.call("Page.navigate", url=url)
    wait_for(api, "document.querySelector('#result')?.textContent === 'Ready to measure.'")
    api.evaluate("window.farm=document.querySelector('iframe').contentWindow;window.viewer=farm.flintViewer;0")
    assert api.evaluate("!farm.document.querySelector('canvas').dataset.refinedMeshes")
    # Test a real strip of the 61,952-triangle surface with an off-property miss.
    api.evaluate("""window.rays=Array.from({length:128},(_,i)=>[-110+300*i/127,150,11.35,0,-1,0]);
        rays.push([999,150,999,0,-1,0]); window.fullReady=false;
        window.precise=viewer.raycastMeshBatch('Walking surface',rays).then(r=>{fullReady=true;return r});0""")
    assert not api.evaluate("fullReady"), "An exact measurement used coarse geometry"
    server.allow_detail.set()
    wait_for(api, "+farm.document.querySelector('canvas').dataset.refinedMeshes === 2")
    assert api.evaluate("+farm.document.querySelector('canvas').dataset.refinedTextures") == 3
    result = api.evaluate("""(async()=>{
        const cpu=await precise; const t=performance.now();
        const gpu=await viewer.raycastMeshBatch('Walking surface',rays,{backend:'webgpu'});
        const delta=Math.max(...cpu.distances.map((d,i)=>Math.abs(d-gpu.distances[i])));
        return [cpu.distances[0],cpu.distances.at(-1),gpu.backend,delta,performance.now()-t,gpu.fallback];
    })()""")
    assert result[0] > 0 and result[1] == -1 and result[3] < .0002, result
    if require_gpu:
        assert result[2] == "webgpu", result
    if result[2] == "webgpu":
        adapter=api.evaluate("""(async()=>{
          const a=await farm.navigator.gpu.requestAdapter(); return [a?.info?.vendor,a?.info?.isFallbackAdapter];
        })()""")
        print(f"WebGPU adapter vendor {adapter[0]}, fallback adapter {adapter[1]}")
        assert api.evaluate("""(async()=>{
          const device=farm.testGpuDevice;
          Object.defineProperty(farm.navigator,'gpu',{value:undefined,configurable:true});
          device.destroy(); await device.lost;
          const retried=await viewer.raycastMeshBatch('Walking surface',rays,{backend:'webgpu'});
          const cpu=await precise;
          return retried.backend==='cpu' && retried.distances.every((d,i)=>d===cpu.distances[i]);
        })()"""), "Device-loss fallback did not match CPU results"
    prop=Path(__file__).resolve().parents[3]/"examples/sketches/learn/first_prop/prop.glb"
    api.evaluate("window.embedProbe=Uint8Array.from(atob('"+base64.b64encode(prop.read_bytes()).decode()+"'),c=>c.charCodeAt(0))")
    assert api.evaluate("""(async()=>{
      const {mountFlint}=await import('./flint-viewer.mjs');
      const host=document.createElement('div');document.body.append(host);
      for (let i=0;i<2;i++) {
        const extra=mountFlint(host,'group-controls.html');await extra.ready;
        const baseline=extra.resources();
        const model=await extra.loadModel(new Blob([embedProbe]));
        if(extra.resources().modelInstances!==baseline.modelInstances+1)return false;
        model.remove();
        if(Object.entries(baseline).some(([k,v])=>extra.resources()[k]!==v))return false;
        extra.resize(240,200);const id=extra.find('Core');
        if (id<0 || host.firstChild.getBoundingClientRect().width!==240) return false;
        const off=extra.onPick(()=>{}); off(); extra.setVisible('Core',false);
        extra.dispose();
        if (host.childElementCount || viewer!==farm.flintViewer || viewer.find('Walking surface')<0) return false;
      }
      const early=mountFlint(host,'group-controls.html');early.dispose();
      try {await early.ready;return false;} catch(e) {return e.name==='AbortError';}
    })()"""), "Independent mount, resize, subscription, or disposal failed"
    api.call("Network.enable")
    api.call("Network.setCacheDisabled",cacheDisabled=True)
    api.call("Network.setBlockedURLs",urls=["*.deflate"])
    api.call("Page.reload",ignoreCache=True)
    wait_for(api, "document.querySelector('iframe')?.contentDocument?.querySelector('canvas')?.dataset.refinedMeshes === '0'")
    assert api.evaluate("""(async()=>{
      const child=document.querySelector('iframe').contentWindow;
      if (child.flintViewer.find('Walking surface')<0 || child.document.getElementById('error').textContent) return false;
      try { await child.flintViewer.raycastMeshBatch('Walking surface',[[0,200,0,0,-1,0]]); return false; }
      catch(error) { return error.message.includes('Detailed mesh is unavailable'); }
    })()"""), "A missing sidecar prevented exploration or produced a false full-resolution measurement"
    print(f"Coarse view usable before sidecar delivery, 2 meshes and 3 textures restored. "
          f"129 CPU/{result[2]} queries agreed within {result[3]:.8f} m. Embed lifecycle passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("--browser", default=shutil.which("google-chrome") or shutil.which("chromium"))
    parser.add_argument("--require-webgpu", action="store_true")
    args = parser.parse_args()
    if not args.browser:
        parser.error("Chrome or Chromium is required")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(GalleryHandler,directory=str(args.gallery.resolve()))) as server:
        server.allow_detail = Event()
        worker=Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.chdir(tmp), chrome(args.browser) as api:
                exercise(api, server, args.require_webgpu)
        finally:
            server.allow_detail.set()
            server.shutdown()
            worker.join()
