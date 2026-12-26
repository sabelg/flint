"""Check rendering, picking, collision and transferring edits on the Hartwell property export."""
import argparse
import contextlib
import json
from pathlib import Path
import shutil
import tempfile
import time

from web_runtime_check import chrome


def wait_for(api, expression):
    until = time.monotonic() + 30
    while time.monotonic() < until:
        if api.evaluate(expression):
            return
        time.sleep(.1)
    raise RuntimeError("Timed out waiting for " + expression)


def open_farm(api, page):
    api.call("Page.navigate", url=page.as_uri())
    wait_for(api, "!!window.flintViewer && document.querySelector('#object')?.options.length === 2")
    api.evaluate("document.getElementById('edit').click()")


def click(api, button):
    api.evaluate(f"document.getElementById({json.dumps(button)}).click()")


def exercise(api):
    # Use a complete, rectangular surveyed footprint with an unambiguous interior anchor.
    obj = api.evaluate("farmData.objects.find(o => o.id === 'massgis-217001_911536')")
    api.evaluate("""const choose=document.getElementById('object');
        choose.value=farmData.objects.findIndex(o=>o.id==='massgis-217001_911536');
        choose.onchange();""")
    for field, value in (("east",20),("south",20),("angle",90)):
        api.evaluate(f"document.getElementById('{field}').value={value}")
    click(api, "apply")
    click(api, "undo")
    assert api.evaluate("document.getElementById('east').valueAsNumber") == 0
    click(api, "redo")
    assert api.evaluate("document.getElementById('east').valueAsNumber") == 20
    click(api, "map")
    api.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
    x,z = obj["x"],obj["z"]
    rays = [[x,1000,z,0,-1,0],[x-20,1000,z+20,0,-1,0]]
    hit = api.evaluate(f"flintViewer.raycastMeshBatch({json.dumps(obj['id'])},{json.dumps(rays)})"
                       ".then(r=>Array.from(r.distances))")
    assert hit[0] == -1 and hit[1]>0, hit
    for x,z,can_enter in [(x-20,z+20,False),(x,z,True)]:
        click(api, "map")
        api.evaluate(f"""(()=>{{const el=document.getElementById('locator'),r=el.getBoundingClientRect();
            el.onclick({{currentTarget:el,clientX:r.left+(64-({x}))/128*r.width,
                         clientY:r.top+(({z})+64)/128*r.height}})}})()""")
        assert api.evaluate("document.querySelector('#walk').getAttribute('aria-pressed')==='true'") == can_enter
    return api.evaluate("localStorage.getItem('flint.scene-edits.v1.'+farmData.id)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("--chrome", default=shutil.which("google-chrome") or shutil.which("chromium"))
    args = parser.parse_args()
    page = args.page.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for device in ["first", "second"]:
            profile = tmp/device
            profile.mkdir()
            with contextlib.chdir(profile), chrome(args.chrome) as api:
                open_farm(api, page)
                if device == "first":
                    (tmp/"edits.json").write_text(exercise(api))
                else:
                    assert api.evaluate("!localStorage.getItem('flint.scene-edits.v1.'+farmData.id)")
                    root = api.call("DOM.getDocument")["root"]["nodeId"]
                    upload = api.call("DOM.querySelector",nodeId=root,selector="#edit-file")["nodeId"]
                    api.call("DOM.setFileInputFiles",nodeId=upload,files=[str(tmp/"edits.json")])
                    wait_for(api,"document.getElementById('notice').textContent.includes('Imported')")
                    assert json.loads(api.evaluate("localStorage.getItem('flint.scene-edits.v1.'+farmData.id)")) == json.loads((tmp/"edits.json").read_text())
    print("Hartwell relocation, picking, collision, undo/redo and independent-profile import passed.")


if __name__ == "__main__":
    main()
