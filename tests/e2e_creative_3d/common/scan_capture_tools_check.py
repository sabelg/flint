"""Check the scanner's surface tools and a Maroon retarget export on served gallery pages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from web_runtime_check import chrome


def check(api, url, take):
    api.call("Page.enable")
    api.call("Page.navigate",url=url+"/scanner.html")
    run=api.evaluate

    def wait(condition):
        deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            if run(condition):
                return
            time.sleep(.08)
        raise AssertionError((condition,run("document.querySelector('#status')?.textContent")))

    def pick(u,v):
        x,y=run(f"(()=>{{const r=document.querySelector('#model').getBoundingClientRect();return [r.x+r.width*{u},r.y+r.height*{v}]}})()")
        for kind in ["mousePressed","mouseReleased"]:
            api.call("Input.dispatchMouseEvent",type=kind,x=x,y=y,button="left",clickCount=1)

    wait("document.querySelector('#sample')?.onclick && !document.querySelector('#sample').disabled")
    run("document.querySelector('#sample').click()")
    wait("document.querySelector('#download').href.startsWith('blob:') && !document.querySelector('#build').disabled")
    run("""window.result=async()=>{
      const b=await(await fetch(document.querySelector('#download').href)).arrayBuffer(),n=new DataView(b).getUint32(12,true);
      return JSON.parse(new TextDecoder().decode(new Uint8Array(b,20,n)))};
      document.querySelector('#surfaceTools').open=true;
      window.action=name=>{const a=document.querySelector('#surfaceAction');a.value=name;a.onchange()};
      action('scale');""")
    pick(.5,.4)
    wait("document.querySelector('#surfaceHint').textContent.startsWith('First point')")
    pick(.5,.57)
    wait("document.querySelector('#surfaceHint').textContent.includes('Measured scale applied')")
    assert abs(run("result().then(j=>j.accessors[0].max[1])")-.24)>.001
    run("action('grip')")
    pick(.5,.5)
    wait("document.querySelector('#surfaceHint').textContent.includes('Hand grip saved')")
    assert len(run("result().then(j=>j.nodes[0].extras.flintGrip)"))==3
    run("action('pivot')")
    pick(.5,.48)
    wait("document.querySelector('#surfaceHint').textContent.includes('rotates around')")
    assert run("result().then(j=>j.accessors[0].min[1])")<-.01
    run("action('repair')")
    pick(.5,.5)
    wait("document.querySelector('#status').textContent.includes('Other views are saved')")
    run("document.querySelector('#above').click()")
    wait("document.querySelector('#slots').children.length===12")
    api.call("Page.reload")
    wait("document.querySelector('#slots')?.children.length===12")
    api.call("Page.navigate",url=url+"/acting.html")
    wait("!!document.querySelector('#maroon')?.onclick")
    run("""(async()=>{
      const db=await new Promise(r=>{const q=indexedDB.open('flint-acting',1);q.onsuccess=()=>r(q.result)});
      const tx=db.transaction('takes','readwrite');tx.objectStore('takes').put("""+json.dumps(take)+""",'latest');
      await new Promise(r=>tx.oncomplete=r);db.close()})()""")
    api.call("Page.reload")
    wait("document.querySelector('#draftStatus')?.textContent.includes('restored')")
    run("document.querySelector('#maroon').click()")
    wait("document.querySelector('#character').textContent==='Maroon'")
    run("""const create=URL.createObjectURL.bind(URL);
      URL.createObjectURL=blob=>{if(blob.type==='model/gltf-binary')window.output=blob;return create(blob)};
      document.querySelector('#floorLock').click();document.querySelector('#targetHeight').value=170;
      document.querySelector('#export').click();""")
    wait("window.output?.size>500000")
    assert run("""(async()=>{const b=await output.arrayBuffer(),n=new DataView(b).getUint32(12,true);
      const d=JSON.parse(new TextDecoder().decode(new Uint8Array(b,20,n)));
      return d.animations[0].name==='Acting'&&d.skins[0].joints.length>40&&d.nodes.at(-1).scale[0]<1})()""")
    print("PASS calibrated surface measurement, pivot, grip, coverage repair, tilted draft restore, and Maroon height-adjusted acting export.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery")
    parser.add_argument("--browser",default="/usr/bin/google-chrome")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    take=json.loads(subprocess.check_output(["node","--input-type=module","-e","""
      import {armFrames} from './tests/e2e_creative_3d/common/scanner_figure_fixture.mjs';
      import {makeTake} from './examples/art_gallery/scan/rig.mjs';
      console.log(JSON.stringify(makeTake(armFrames())));
    """],cwd=root))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        os.chdir(profile)
        with chrome(args.browser) as api:
            check(api,args.gallery.rstrip("/"),take)
