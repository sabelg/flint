"""Exercise a scanner-authored textured GLB, a rigged GLB and failed replacement in the live gallery."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from web_runtime_check import chrome

ROOT = Path(__file__).resolve().parents[3]


def scan_fixture(directory, api):
    photo = api.evaluate("""(()=>{
        const c=document.createElement('canvas');c.width=c.height=8;
        const ctx=c.getContext('2d');ctx.fillStyle='#d43a23';ctx.fillRect(0,0,8,8);
        return c.toDataURL('image/jpeg').split(',')[1];
    })()""")
    path = directory / "Phone scan.glb"
    subprocess.run(["node", "--input-type=module", "-e", """
        import {writeFileSync} from 'node:fs';
        import {encodeGLB} from './examples/art_gallery/scan/asset.mjs';
        const mesh={position:Float32Array.of(-1,0,-1, 0,0,1, 1,0,-1),
          normal:Float32Array.of(0,1,0, 0,1,0, 0,1,0),uv:Float32Array.of(0,0,.5,1,1,0),
          indices:Uint32Array.of(0,1,2)};
        writeFileSync(process.argv[1],encodeGLB(mesh,Buffer.from(process.argv[2],'base64')));
    """, str(path), photo], cwd=ROOT, check=True)
    return path


def check(api, page, fixture):
    api.call("Page.enable")
    api.call("Emulation.setDeviceMetricsOverride", width=412, height=740, deviceScaleFactor=1, mobile=True)
    api.call("Page.addScriptToEvaluateOnNewDocument", source="""
      Object.defineProperty(window,'flintPresentation',{set(p){this.presentation=p;const mount=p.mount;
        p.mount=args=>{window.read=args.read;window.groups=args.scene;window.input=args.control;window.project=args.project;
          const ui=mount(args),update=ui.update;ui.update=t=>{if(window.drive)drive();
            if(args.read(312)===28)window.trunkImpulse=args.read(313);return update(t)};return ui}},get(){return this.presentation}});
      window.waitFor=async (f,stop=performance.now()+25000)=>{while(!f()){
        if(performance.now()>stop || /stopped|Reload/.test(document.querySelector('#error')?.textContent||''))
          throw Error((document.querySelector('#error')?.textContent||'timeout')+' '+f+' '+document.querySelector('.model-status')?.textContent);
        await new Promise(r=>setTimeout(r,25))}};
    """)
    api.call("Page.navigate", url=page)
    run = api.evaluate
    run("waitFor(()=>window.flintViewer && !document.querySelector('.add').disabled)")
    doc = api.call("DOM.getDocument")["root"]["nodeId"]
    picker = api.call("DOM.querySelector", nodeId=doc, selector=".file")["nodeId"]

    def choose(path):
        api.call("DOM.setFileInputFiles", nodeId=picker, files=[str(path)])
        run("waitFor(()=>document.querySelector('.model-status').textContent===" + repr(path.name) + ")")

    # Exercise desktop drag-and-drop for the scan, and the normal chooser for replacement.
    run("""document.querySelector('.file').addEventListener('change',event=>{
        event.stopImmediatePropagation();const transfer=new DataTransfer();
        transfer.items.add(event.target.files[0]);event.target.value='';
        document.querySelector('canvas').dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:transfer}));
      },{capture:true,once:true})""")
    choose(fixture)
    assert run("!groups.group('Trail parcel').visible && flintViewer.find('Imported model 1')>=0")
    run("waitFor(()=>!document.querySelector('.use').disabled && read(29)===1)")
    run("waitFor(()=>Math.abs(read(301)-read(304))<.001 && Math.abs(read(307))<.01)")
    pick = run("""(()=>{
      return flintViewer.pickAt(...project(read(300),read(301),read(302)));
    })()""")
    assert pick and 'Imported model 1' in pick["names"], pick
    run("document.querySelector('.use').click();waitFor(()=>read(311)===1)")
    run("waitFor(()=>read(301)>2 && document.querySelector('.use').textContent==='Throw' && !document.querySelector('.use').disabled)")
    run("document.querySelector('.use').click();waitFor(()=>read(311)===0 && read(307)>0)")
    run("waitFor(()=>read(301)<.06 && Math.abs(read(307))<.1)")
    hit = run("flintViewer.raycastMeshBatch('Imported model 1',[[read(300),read(301)+2,read(302),0,-1,0]],{backend:'cpu'}).then(hit=>Array.from(hit.distances))")
    assert hit[0] > 1.9, hit

    bad = fixture.with_name("Invalid.glb")
    bad.write_bytes(bytes(64))
    api.call("DOM.setFileInputFiles", nodeId=picker, files=[str(bad)])
    run("waitFor(()=>document.querySelector('.model-status').textContent.includes('glTF'))")
    assert run("flintViewer.find('Imported model 1')>=0 && !document.querySelector('.remove').hidden")

    choose(ROOT / "examples/sketches/maroon_glade/maroon.glb")
    assert run("flintViewer.find('Imported model 1')===-1 && document.querySelector('select').options.length===7")
    run("document.querySelector('.use').click();waitFor(()=>read(311)===1)")
    # Keep the controller running across two CDP calls. The whole walk shares
    # one 25s simulation deadline, and each call still has its 20s transport limit.
    run("""window.walkDeadline=performance.now()+25000;
      window.remaining=()=>Math.hypot(9.9-read(0),read(2));
      window.drive=()=>{
        const d=Math.max(.25,remaining());
        input(0,(9.9-read(0))/d);input(1,-read(2)/d);
      };
      waitFor(()=>remaining()<5,walkDeadline)""")
    run("""waitFor(()=>remaining()<.06,walkDeadline).finally(()=>{
        window.drive=null;input(0,0);input(1,0);
      })""")
    run("input(0,0);input(1,1);waitFor(()=>read(2)>=2.5).then(()=>input(1,0))")
    run("document.querySelector('.use').click();waitFor(()=>window.trunkImpulse>0)")
    run("const sel=document.querySelector('select');sel.value='Maroon_Walk';sel.dispatchEvent(new Event('change'))")
    run("let c=document.querySelector('canvas'),gl=c.getContext('webgl2'),ext=gl.getExtension('WEBGL_lose_context');"
        "ext.loseContext();setTimeout(()=>ext.restoreContext(),250);waitFor(()=>!gl.isContextLost())")
    run("document.querySelector('.remove').click();waitFor(()=>groups.group('Trail parcel').visible && document.querySelector('.remove').hidden)")
    # Real UI, persistence by GLB content, and the simulated contact between two crates.
    api.call("Page.navigate", url=page)
    run("waitFor(()=>window.flintViewer && !document.querySelector('.add').disabled)")
    doc = api.call("DOM.getDocument")["root"]["nodeId"]
    picker = api.call("DOM.querySelector", nodeId=doc, selector=".file")["nodeId"]
    choose(fixture)
    run("""window.setting=(sel,value)=>{const e=document.querySelector(sel);e.value=value;
        e.dispatchEvent(new Event('change'))};setting('.size','1.5');setting('.mass','4');
        waitFor(()=>read(309)===4 && Math.abs(read(303)-.75)<.001)""")
    run("waitFor(()=>!document.querySelector('.stack').disabled && Math.abs(read(301)-read(304))<.001 && Math.abs(read(307))<.02)")
    run("document.querySelector('.stack').click();waitFor(()=>document.querySelector('.preset-status').textContent.includes('base supports'))")
    run("waitFor(()=>Math.abs(read(301)-3*read(304))<.001 && Math.abs(read(307))<.02)")
    run("setting('.preset','1');waitFor(()=>read(314)===1)")
    run("document.querySelector('.remove').click()")
    api.call("Page.navigate", url=page)
    run("waitFor(()=>window.flintViewer && !document.querySelector('.add').disabled)")
    doc = api.call("DOM.getDocument")["root"]["nodeId"]
    picker = api.call("DOM.querySelector", nodeId=doc, selector=".file")["nodeId"]
    rename = fixture.with_name("Same scan renamed.glb")
    rename.write_bytes(fixture.read_bytes())
    choose(rename)
    assert run("read(314)===1 && read(309)===4 && document.querySelector('.size').value==='1.5'")
    run("const preset=document.querySelector('.preset');preset.value='2';preset.dispatchEvent(new Event('change'));waitFor(()=>!document.querySelector('.smash').disabled && read(29)>0)")
    run("document.querySelector('.smash').click();waitFor(()=>read(315)===1 && !document.querySelector('.recover').hidden)")
    run("document.querySelector('.recover').click();waitFor(()=>read(315)===0 && read(309)===4)")
    assert run("!document.querySelector('#error').textContent")
    print("Passed scan drop, screen picking, carry, throw, landing raycast, failed replacement, seven-clip model, trunk impact, context restore, crate stacking, per-asset size/mass, rock break and restore.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page")
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    page = args.page if "://" in args.page else Path(args.page).resolve().as_uri()
    with tempfile.TemporaryDirectory() as profile:
        os.chdir(profile)
        with chrome(args.browser) as api:
            check(api, page, scan_fixture(Path(profile), api))
