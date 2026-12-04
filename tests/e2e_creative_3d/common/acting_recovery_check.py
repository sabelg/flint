"""Exercise recovery against a served acting.html and a full-body Y4M camera fixture."""
import argparse
import os
from pathlib import Path
import shlex
import tempfile
import time

from web_runtime_check import chrome


def check(browser, url):
    with chrome(browser) as tab:
        tab.call("Page.enable")
        tab.call("Emulation.setDeviceMetricsOverride", width=412, height=915, deviceScaleFactor=1, mobile=True)
        tab.call("Page.navigate", url=url)
        element = lambda name: f"document.getElementById('{name}')"

        def wait(expression):
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if tab.evaluate(expression):
                    return
                time.sleep(.1)
            raise RuntimeError((expression, tab.evaluate(element("status") + "?.textContent")))

        def click(name):
            tab.evaluate(element(name) + ".click()")

        def reload():
            tab.call("Page.reload")
            wait("!!" + element("camera") + "?.onclick")

        def capture():
            click("camera")
            wait("!" + element("record") + ".hidden")
            click("record")
            wait(element("status") + ".textContent.includes('Recording body motion')")
            time.sleep(1.2)

        wait("!!" + element("camera") + "?.onclick")
        capture()
        tab.evaluate("window.testTrack=" + element("footage") + ".srcObject.getVideoTracks()[0];"
                     "window.testTrack.dispatchEvent(new Event('ended'))")
        wait(element("draftStatus") + ".textContent.includes('Motion saved')")
        assert tab.evaluate("window.testTrack.readyState === 'ended'")
        assert tab.evaluate(element("status") + ".textContent.includes('Camera disconnected')")
        duration = tab.evaluate(element("time") + ".max")

        reload()
        wait(element("draftStatus") + ".textContent.includes('restored')")
        assert tab.evaluate(element("time") + ".max") == duration
        tab.evaluate("const create=URL.createObjectURL.bind(URL); URL.createObjectURL=blob=>{"
                     "if(blob.type==='model/gltf-binary')window.exportedTake=blob;return create(blob)}")
        click("export")
        wait("window.exportedTake?.size > 100")
        clip = tab.evaluate("""(async()=>{
          const bytes=await window.exportedTake.arrayBuffer(),size=new DataView(bytes).getUint32(12,true);
          return JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,20,size))).animations[0].name;
        })()""")
        assert clip == "Acting"
        # Cancel a solo countdown. The previous usable take stays available.
        tab.evaluate(element("delay") + ".value='10'")
        click("camera")
        wait("!" + element("record") + ".hidden")
        click("record")
        assert tab.evaluate(element("count") + ".textContent") == "10"
        click("stop")
        assert tab.evaluate("!" + element("export") + ".hidden")

        tab.evaluate(element("delay") + ".value='3'")
        capture()
        tab.evaluate("dispatchEvent(new Event('pagehide'))")
        wait(element("draftStatus") + ".textContent.includes('Motion saved')")
        assert tab.evaluate(element("status") + ".textContent.includes('Capture interrupted')")
        reload()
        wait(element("draftStatus") + ".textContent.includes('restored')")
        tab.evaluate("window.confirm=()=>false")
        click("discard")
        assert tab.evaluate("!" + element("export") + ".hidden")
        tab.evaluate("window.confirm=()=>true")
        click("discard")
        wait(element("status") + ".textContent === 'Take discarded.'")
        reload()
        empty = tab.evaluate("""(async()=>{
          const db=await new Promise(r=>{const q=indexedDB.open('flint-acting',1);q.onsuccess=()=>r(q.result)});
          const count=await new Promise(r=>{const q=db.transaction('takes').objectStore('takes').count();
            q.onsuccess=()=>r(q.result)});db.close();return count===0;
        })()""")
        assert empty and tab.evaluate(element("export") + ".hidden")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--chrome", required=True, type=Path)
    parser.add_argument("--camera-y4m", required=True, type=Path)
    args = parser.parse_args()
    executable, fixture = args.chrome.resolve(strict=True), args.camera_y4m.resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        initial = Path.cwd()
        try:
            os.chdir(directory)
            wrapper = Path(directory) / "camera-chrome"
            wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(str(executable)) +
                               " --use-fake-ui-for-media-stream --use-fake-device-for-media-stream " +
                               shlex.quote("--use-file-for-fake-video-capture=" + str(fixture)) + ' "$@"\n')
            wrapper.chmod(0o700)
            check(str(wrapper), args.url)
        finally:
            os.chdir(initial)
    print("Passed mobile acting recovery, restored animation export, solo countdown and persistent discard.")
