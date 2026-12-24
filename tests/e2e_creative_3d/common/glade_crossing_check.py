"""Play Bell Crossing with a trail stone, then save, reload and play a phone-model remix."""
import argparse
import functools
import threading
from http.server import ThreadingHTTPServer
from glade_scan_handoff_check import QuietHandler
import os
import tempfile
from functools import partial
from pathlib import Path

from glade_import_check import scan_fixture
from web_runtime_check import chrome


def check(api, url, scratch):
    api.call("Page.enable")
    api.call("Emulation.setDeviceMetricsOverride", width=412, height=740, deviceScaleFactor=1, mobile=True)
    api.call("Page.addScriptToEvaluateOnNewDocument", source="""
      window.waitFor=async f=>{const end=performance.now()+60000;while(!f()){
        if(performance.now()>end)throw Error('Timeout '+f+' at '+(window.read?[read(0),read(2),read(252),read(352),read(353)]:location));
        await new Promise(r=>setTimeout(r,25))}};
      Object.defineProperty(window,'flintPresentation',{set(p){this.p=p;const mount=p.mount;
        p.mount=args=>{window.input=args.control;window.read=args.read;const ui=mount(args),original=ui.update;
          ui.update=t=>{if(window.steer)steer();return original(t)};return ui}},get(){return this.p}});
      window.go=async(x,z)=>{
        window.steer=()=>{const dx=x-read(0),dz=z-read(2),d=Math.max(.18,Math.hypot(dx,dz));
          input(0,dx/d);input(1,dz/d)};
        try{await waitFor(()=>Math.hypot(x-read(0),z-read(2))<.13)}
        finally{window.steer=null;input(0,0);input(1,0)}
      };
    """)
    run = partial(api.evaluate, response_timeout=70)
    def ready():
        run("waitFor(()=>document.querySelector('#glade')?.dataset.ready==='yes')")
    def use(label):
        run("waitFor(()=>document.querySelector('.use').textContent==="+repr(label)+"&&!document.querySelector('.use').disabled)")
        run("document.querySelector('.use').click()")
    def deck_height():
        distance = run("flintViewer.raycastMeshBatch('Crossing deck',[[0,6,11,0,-1,0]],{backend:'cpu'}).then(r=>r.distances[0])")
        return 6-distance if distance>=0 else None
    def solve(x, z):
        run("go(-2,6.35)")
        use("Set weight")
        run("waitFor(()=>read(252)===1)")
        height = deck_height()
        assert height is not None and abs(height)<.4, ("open deck",height)
        run("go(0,6.7)")
        run("go(0,13)")
        run(f"go({x},{z})")
        use("Ring bell")
        run("waitFor(()=>document.querySelector('#glade').dataset.quest==='complete')")
    api.call("Page.navigate", url=url)
    ready()
    assert run("Object.values(JSON.parse(document.getElementById('flint-audio-bank').textContent)).every(sample=>atob(sample).startsWith('RIFF'))")
    assert deck_height() is None, ("raised deck",deck_height())
    run("go(-5,6.9)")
    run("input(1,1);waitFor(()=>read(2)>7.91).then(()=>new Promise(r=>setTimeout(r,220))).then(()=>input(1,0))")
    assert run("read(2)<8 && read(252)===0")
    run("go(-4,3.3)")
    run("go(-2.45,3.3)")
    use("Lift")
    solve(0, 15)
    # Follow the marker path to the mill and release the ball. The same pressure
    # plate primitive opens a second, physically traversable gate.
    run("go(-6.4,14.5)")
    use("Release ball")
    run("waitFor(()=>read(353)===2)")
    assert run("read(352)>17.4 && document.querySelector('#glade').dataset.mill==='open'")
    gate = run("flintViewer.raycastMeshBatch('Mill gate',[[-6.4,.6,17,0,0,1],[-6.4,3.4,17,0,0,1]],{backend:'cpu'}).then(r=>Array.from(r.distances))")
    assert gate[0]<0 and gate[1]>0, gate
    run("go(-6.4,19.7)")
    run("go(0,12.8)")
    run("go(6.4,13)")
    run("go(6.4,17.5)")
    run("waitFor(()=>read(247)===32)")
    height=run("flintViewer.raycastMeshBatch('Mill overlook',[[6.4,4,read(2),0,-1,0]],{backend:'cpu'}).then(r=>4-r.distances[0])")
    assert abs(height-run("read(1)"))<.04, ("mill slope",height,run("read(1)"))
    run("go(6.4,16.4)")
    run("waitFor(()=>read(247)===34)")
    run("document.querySelector('.remix').click()")
    run("const w=document.querySelector('#quest-weight');w.value='model';w.onchange();document.querySelector('#quest-bell').value='right'")
    picker = api.call("DOM.querySelector", nodeId=api.call("DOM.getDocument")["root"]["nodeId"], selector="#quest-file")["nodeId"]
    api.call("DOM.setFileInputFiles", nodeId=picker, files=[str(scan_fixture(scratch,api))])
    run("document.querySelector('#quest-editor .save').click();waitFor(()=>location.search.includes('quest=mine'))")
    run("waitFor(()=>read(252)===0 && Math.hypot(read(300),read(302))<2)")
    api.call("Page.reload")
    ready()
    run("waitFor(()=>read(253)>3 && document.querySelector('.model-status').textContent==='Phone scan.glb')")
    use("Lift")
    run("waitFor(()=>read(311)===1)")
    solve(3.8, 17.5)
    print("Passed bridge, mill ball and gate, timber incline with both directional poses, embedded footsteps, saved GLB remix and scan-weight crossing.")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("url")
    args.add_argument("--browser",default="/usr/bin/google-chrome")
    opts = args.parse_args()
    source = None if "://" in opts.url else Path(opts.url).resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        os.chdir(path)
        with chrome(opts.browser) as api:
            if source is None:
                check(api, opts.url, Path(path))
            else:
                handler=functools.partial(QuietHandler,directory=source.parent)
                with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
                    threading.Thread(target=server.serve_forever,daemon=True).start()
                    try:
                        check(api,f"http://127.0.0.1:{server.server_port}/{source.name}",Path(path))
                    finally:
                        server.shutdown()
