"""Exercise competing props, their grip preview and weight-dependent lift in the exported game."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from glade_import_check import scan_fixture
from web_runtime_check import chrome


def check(api, url, directory):
    fixture = scan_fixture(directory, api)
    api.call("Page.enable")
    api.call("Page.addScriptToEvaluateOnNewDocument", source="""
        Object.defineProperty(window,'flintPresentation',{set(p){this.p=p;const mount=p.mount;
          p.mount=a=>{window.read=a.read;window.input=a.control;return mount(a)}},get(){return this.p}});
        window.until=async f=>{const stop=performance.now()+20000;while(!f()){
          if(performance.now()>stop)throw Error('Timed out: '+f);
          await new Promise(requestAnimationFrame)}};
        window.el=s=>document.querySelector(s);
        window.setMass=n=>{el('.mass').value=n;el('.mass').dispatchEvent(new Event('change'))};
        window.place=(slot,x,z)=>{input(1000+slot*16,x);input(1002+slot*16,z)};
        window.focusName=()=>el('.prop-focus').hidden?'':el('.prop-focus span').textContent;
    """)
    api.call("Page.navigate", url=url)
    run = api.evaluate
    run("until(()=>window.read&&window.flintViewer&&!el('.add').disabled)")
    picker = api.call("DOM.querySelector", nodeId=api.call("DOM.getDocument")["root"]["nodeId"],
                      selector=".file")["nodeId"]

    def choose(name, mass):
        file = directory / name
        file.write_bytes(fixture.read_bytes())
        api.call("DOM.setFileInputFiles", nodeId=picker, files=[str(file)])
        run("until(()=>el('.model-status').textContent===" + json.dumps(name) + ")")
        run(f"setMass({mass})")

    choose("Camp lantern.glb", .5)
    run("el('.retain').click();until(()=>el('.scene-items').options.length===2)")
    choose("Oak crate.glb", 12)
    # Keep two imported props and the spawn boulder within reach. The nearer
    # surface wins, even when it belongs to a previously parked asset.
    run("place(6,-.75,-.36);place(0,-1.55,-.40);until(()=>focusName()==='Camp lantern.glb')")
    assert run("el('.prop-focus i').style.left!==el('.prop-focus i:last-child').style.left")
    api.call("Input.dispatchKeyEvent", type="keyDown", code="KeyE", key="e", windowsVirtualKeyCode=69)
    api.call("Input.dispatchKeyEvent", type="keyUp", code="KeyE", key="e", windowsVirtualKeyCode=69)
    run("until(()=>read(311)>0 && read(309)===.5 && el('.use').textContent==='Throw')")
    assert run("el('.prop-focus').hidden && read(301)>2.25")
    run("el('.use').click();until(()=>!read(311) && read(24)===0)")
    run("until(()=>el('#glade').dataset.impactVoice==='metal')")
    run("place(0,0,-2.8);place(6,-.75,-.36);until(()=>focusName()==='Oak crate.glb')")
    run("el('.use').click();until(()=>read(311) && read(309)===12)")
    assert run("el('.use').disabled && read(24)>.15 && el('.use').textContent==='Lifting…'")
    run("until(()=>!el('.use').disabled && el('.use').textContent==='Throw')")
    run("el('.use').click();until(()=>el('#glade').dataset.impactVoice==='wood')")
    print("Passed nearby rock and prop selection, two grip contacts, light and heavy lifts, and distinct lantern and wood impacts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("page")
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    url = args.page if "://" in args.page else Path(args.page).resolve().as_uri()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.chdir(folder)
        with chrome(args.browser) as api:
            check(api, url, Path(folder))
