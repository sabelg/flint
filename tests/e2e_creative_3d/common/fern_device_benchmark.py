"""Verify the downloadable six-pass device report using mobile Chrome emulation."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from furnish import GALLERY
from furnish.review_render import browser


def check(url=None):
    with browser(GALLERY) as (c, local_url), tempfile.TemporaryDirectory() as folder:
        c.call(
            "Emulation.setDeviceMetricsOverride",
            width=390,
            height=844,
            deviceScaleFactor=1,
            mobile=True,
        )
        c.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=folder)
        c.call("Page.navigate", url=url or local_url + "benchmark.html")
        deadline = time.monotonic() + 180
        while not c.evaluate("Boolean(document.querySelector('#run')?.onclick)"):
            if time.monotonic() > deadline:
                raise RuntimeError("Benchmark page did not open")
            time.sleep(0.15)
        c.evaluate("document.getElementById('run').click()")
        while c.evaluate("document.getElementById('run').disabled"):
            if time.monotonic() > deadline:
                raise RuntimeError("Benchmark did not finish")
            time.sleep(0.25)
        assert c.evaluate("!document.getElementById('export').disabled"), c.evaluate(
            "progress.textContent"
        )
        c.evaluate("document.getElementById('export').click()")
        path = Path(folder) / "fern-market-benchmark.json"
        deadline = time.monotonic() + 10
        while not path.exists():
            if time.monotonic() > deadline:
                raise RuntimeError("No benchmark download")
            time.sleep(0.1)
        report = json.loads(path.read_text())
        assert set(report["candidates"]) == {"fine", "lean"}
        assert report["order"] == ["fine", "lean", "lean", "fine", "fine", "lean"]
        for row in report["candidates"].values():
            assert len(row["passes"]) == 3
            for p in row["passes"]:
                assert len(p["intervals"]) == len(p["dimensions"]) == len(p["cpuMs"]) == 60
                assert min(p["intervals"]) > 0 and min(p["drawCounts"]) > 0
                assert p["timerSupported"] or not p["gpuDrawMs"]
            s = row["summary"]
            assert 0 < s["medianMs"] <= s["p95Ms"] <= s["p99Ms"] and s["loadMs"] > 0
        assert not c.exceptions, c.exceptions
        print(
            "PASS mobile emulation, six matched benchmark passes, 360 frame intervals, JSON export"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Test a served benchmark page")
    check(parser.parse_args().url)
