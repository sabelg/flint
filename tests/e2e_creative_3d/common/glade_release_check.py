"""Measure the playable Glade route at a gallery base URL and save a release report."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin
from gallery_phone_check import wait
from web_runtime_check import chrome


def run(args):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        previous = Path.cwd()
        try:
            os.chdir(profile)
            with chrome(args.browser, hardware=args.hardware) as api:
                api.call("Page.enable")
                own_target = api.call("Target.getTargetInfo")["targetInfo"]["targetId"]
                api.call("Emulation.setDeviceMetricsOverride", width=412, height=740, deviceScaleFactor=1, mobile=True)
                api.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=5)
                api.call("Page.navigate", url=urljoin(args.url.rstrip("/")+"/", "phone-test.html"))
                wait(api, "!!document.querySelector('#start')?.onclick")
                if args.baseline:
                    previous_report = args.baseline.read_text()
                    api.evaluate("localStorage.setItem('flint.release-baseline.v1',"+json.dumps(previous_report)+")")
                api.evaluate("document.querySelector('#length').value='release';document.querySelector('#start').click()")
                wait(api, "!document.querySelector('#skip').hidden || !document.querySelector('#resultsPanel').hidden", 145)
                assert api.evaluate("document.querySelector('#resultsPanel').hidden"), api.evaluate("document.querySelector('#report').textContent")
                other = api.call("Target.createTarget", url="about:blank", background=False)["targetId"]
                try:
                    api.call("Target.activateTarget", targetId=other)
                    wait(api, "document.hidden", 5)
                    time.sleep(1)
                    api.call("Target.activateTarget", targetId=own_target)
                    wait(api, "!document.hidden", 5)
                finally:
                    api.call("Target.closeTarget", targetId=other)
                wait(api,"!document.querySelector('#resultsPanel').hidden",145)
                report = api.evaluate("JSON.parse(document.querySelector('#report').textContent)")
                assert api.evaluate("import('./scan/glade-release-route.mjs').then(m=>Boolean(m.summaryOf(JSON.parse(document.querySelector('#report').textContent))))"), report
                comparison = api.evaluate("document.querySelector('#comparison').textContent")
        finally:
            os.chdir(previous)
    report["release"] = args.release
    report["lifecycle"] = "Chrome tab switch"
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    if args.hardware and any(s in report["gpu"].lower() for s in ["swiftshader","llvmpipe","software","unknown"]):
        raise SystemExit("Hardware measurement unavailable: "+report["gpu"])
    walk, resume = report["stages"]
    assert report["route"] == "glade-creek-mill-v1"
    assert [s["event"] for s in report["events"]] == ["hidden","visible"], report["events"]
    assert walk["waypoints"] == [[-4,3.3],"Lift","Set weight","bridge",[0,6.7],[0,13],"Ring bell","Release ball","mill",[-6.4,19.7]], walk
    assert resume["waypoints"] == [[-6.4,15],[0,12.8],[6.4,13],[6.4,17.5]], resume
    for row in (walk, resume):
        assert row["state"] == "complete" and row["firstMovementMs"]>0, row
        assert 0 <= row["framesOver33Ms"] <= row["frameIntervals"] and row["p95RenderIntervalMs"]>0, row
        assert row["nearBlackSamples"] == row["emptySamples"] == 0, row
    assert resume["firstVisibleSampleMs"]>=0 and walk["firstMovementMs"]>=walk["loadMs"]
    print(report["gpu"], comparison)
    for row in (walk, resume):
        print(row["name"], "| first movement",row["firstMovementMs"],"ms | p95",row["p95RenderIntervalMs"],
              "ms | over 33 ms", f'{row["framesOver33Ms"]}/{row["frameIntervals"]}', "| recovery image",row.get("firstVisibleSampleMs"))
    if args.baseline and "Compared with" not in comparison:
        raise SystemExit("Incompatible baseline. Match route, GPU, browser, viewport and pixel ratio.")
    if args.require_goal and any(s["p95RenderIntervalMs"]>report["goalMs"] for s in (walk, resume)):
        raise SystemExit("Exceeded release p95 budget.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url",help="Gallery base URL")
    parser.add_argument("--release",required=True,help="Release version or commit under test")
    parser.add_argument("--output",required=True,type=lambda x:Path(x).resolve())
    parser.add_argument("--baseline",type=lambda x:Path(x).resolve(),help="Prior compatible JSON report")
    parser.add_argument("--browser",default="/usr/bin/google-chrome",help="Chrome executable or hardware acceleration wrapper")
    parser.add_argument("--hardware",action="store_true",help="Require a hardware GL driver on this Linux runner")
    parser.add_argument("--require-goal",action="store_true",help="Fail above 33 ms p95 on the selected runner")
    run(parser.parse_args())
