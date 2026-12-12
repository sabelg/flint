"""Exercise the phone test against actual Hilux and Glade exports at a gallery URL."""
import argparse
import os
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin
from web_runtime_check import chrome


def wait(api, expression, seconds=35):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = api.evaluate(expression)
        if value:
            return value
        time.sleep(.12)
    status = api.evaluate("document.querySelector('#status')?.textContent")
    raise AssertionError(f"Timed out: {expression}. Status: {status}")


def run(url, browser):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        old = Path.cwd()
        try:
            os.chdir(profile)
            with chrome(browser) as api:
                api.call("Page.enable")
                api.call("Emulation.setDeviceMetricsOverride", width=412, height=740, deviceScaleFactor=1, mobile=True)
                api.call("Page.navigate", url=urljoin(url.rstrip("/")+"/","phone-test.html"))
                wait(api, "document.readyState==='complete' && !!document.querySelector('#start')?.onclick")
                api.evaluate("document.querySelector('#start').click()")
                # Inject an actual black buffer ahead of the render listener to test classification.
                wait(api, """(() => {
                    if(!document.querySelector('#status').textContent.startsWith('Testing Hilux'))return false;
                    const child=document.querySelector('#scene iframe')?.contentDocument;
                    const canvas=child?.querySelector('canvas');
                    if(!canvas)return false;
                    const gl=canvas.getContext('webgl2');
                    function dark() {
                        gl.clearColor(0,0,0,1); gl.clear(gl.COLOR_BUFFER_BIT); gl.clearColor(0,0,0,0);
                    }
                    canvas.addEventListener('flint-rendered',dark,true);
                    setTimeout(()=>canvas.removeEventListener('flint-rendered',dark,true),1350);
                    return true;
                })()""")
                api.evaluate("document.querySelector('#mark').click()")
                wait(api, "!document.querySelector('#skip').hidden", 65)
                # Simulate only the parent document lifecycle. Device lock / OS compositor
                # recovery remains a physical-phone check.
                api.evaluate("""(() => {
                    Object.defineProperty(document,'hidden',{configurable:true,value:true});
                    document.dispatchEvent(new Event('visibilitychange'));
                    delete document.hidden;
                    document.dispatchEvent(new Event('visibilitychange'));
                })()""")
                wait(api, "!document.querySelector('#resultsPanel').hidden")
                report=api.evaluate("JSON.parse(document.querySelector('#report').textContent)")
                truck,walk,resume=report["stages"]
                assert 0 < truck["nearBlackSamples"] < truck["pixelSamples"], truck
                for row in (truck,walk,resume):
                    assert row["state"]=="complete" and row["drawnFrames"]>=2, row
                    assert row["changedSamples"] and row["p95RenderIntervalMs"]>0, row
                assert walk["walkObserved"] and resume["walkObserved"] and resume["firstVisibleSampleMs"]>=0, resume
                assert report["userSawBlack"] and [s["event"] for s in report["events"]][-2:]==["hidden","visible"], report
                api.evaluate("location.reload()")
                wait(api, "document.querySelector('#status')?.textContent==='Last report from this device.'")
                restored=api.evaluate("JSON.parse(document.querySelector('#report').textContent)")
                assert restored==report
        finally:
            os.chdir(old)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("url",help="Gallery base URL")
    p.add_argument("--browser",default="google-chrome")
    args=p.parse_args()
    run(args.url,args.browser)
    print("Passed rapid orbit and walk, near-black buffer detection, simulated resume, and report persistence.")
