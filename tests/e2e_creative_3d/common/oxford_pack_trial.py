"""Pack the Oxford LOD finalists and verify the winning offline and HTTP delivery."""
import argparse
import base64
from contextlib import contextmanager
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import statistics
import tempfile
from threading import Thread
import time

from oxford_lod_trial import EMBED, ROOT, _launch_chrome, capture, exercise
from city_reconstruction.portable import pack_file


def originals(path):
    return {
        name: base64.b64decode(data, validate=True)
        for name, data in json.loads(EMBED.search(path.read_text())[2]).items()
    }


def check_archive(page, files):
    packed = json.loads(EMBED.search(page.read_text())[2])
    raw = gzip.decompress(base64.b64decode(packed["payload"], validate=True))
    assert len(raw) == packed["length"]
    recovered = {
        name: b"".join(raw[offset : offset + size] for offset, size in ranges)
        for name, ranges in packed["files"]
    }
    assert recovered == files, "a packaged resource changed"


@contextmanager
def serve(pages):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = pages.get(self.path)
            if payload is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:" + str(server.server_port)
        finally:
            server.shutdown()
            thread.join()


def load_times(browser, url, expected):
    browser.call("Page.navigate", url=url)
    deadline = time.monotonic() + 35
    while not browser.evaluate("location.href===" + json.dumps(url) + " && window.districtReadyAt"):
        if time.monotonic() > deadline:
            raise RuntimeError("timed out opening " + url)
        time.sleep(0.05)
    entry = browser.evaluate(
        """(()=>{const n=performance.getEntriesByType("navigation")[0];
      return {ready_ms:window.districtReadyAt,encoded_bytes:n.encodedBodySize};})()"""
    )
    assert entry["encoded_bytes"] == expected
    return entry["ready_ms"]


def verify_downloads(browser, page, files):
    browser.call("Page.navigate", url=page.as_uri())
    deadline = time.monotonic() + 35
    while browser.evaluate("document.querySelector('canvas')?.dataset.ready") != "yes":
        if time.monotonic() > deadline:
            raise RuntimeError("packed district failed to load")
        time.sleep(0.05)
    sites = json.loads(files["district.json"])["buildings"]
    result = browser.evaluate(
        """(async()=>{
      const site=document.querySelector("#site"), canvas=document.querySelector("canvas"), result=[];
      for(const option of Array.from(site.options).filter(o=>o.value!=="")){
        site.value=option.value;site.dispatchEvent(new Event("change"));
        const end=performance.now()+20000;
        while(canvas.dataset.ready!=="yes"){
          if(canvas.dataset.ready==="error"||performance.now()>end)throw Error("building load failed");
          await new Promise(r=>setTimeout(r,25));
        }
        const digests={};
        for(const a of document.querySelectorAll("#links a[download]")){
          const content=await(await fetch(a.href)).arrayBuffer();
          const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",content));
          digests[a.download]=Array.from(hash,x=>x.toString(16).padStart(2,"0")).join("");
        }
        result.push([Number(option.value),digests]);
      }return result;
    })()"""
    )
    assert len(result) == len(sites)
    count = 0
    for i, links in result:
        assert {
            "recipe.json",
            "review.json",
            "review-0.png",
            "building.glb",
            "building.urdf.zip",
        } <= links.keys()
        for name, digest in links.items():
            assert hashlib.sha256(files[sites[i]["folder"] + "/" + name]).hexdigest() == digest
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lod_trial", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    base = args.lod_trial.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    previous = json.loads((base / "report.json").read_text())
    sources = {
        "previous_winner": base / "index.html",
        "gallery": ROOT / "examples/art_gallery/oxford-district/index.html",
    }
    for r in previous["candidates"]:
        if r["passed"]:
            name = "lod-" + str(round(100 * r["budget_ratio"]))
            sources[name] = base / name / "index.html"
    report = {"candidates": {}}
    for name, path in sources.items():
        dest = out / (name + ".html")
        row = pack_file(path, dest)
        check_archive(dest, originals(path))
        report["candidates"][name] = row
    winner = min(sources, key=lambda name: report["candidates"][name]["gzip_bytes"])
    page = out / "index.html"
    page.write_bytes((out / (winner + ".html")).read_bytes())
    files = originals(sources[winner])
    reference = out / "original-frames"
    packed = out / "packed-frames"
    capture(sources[winner].read_text(), reference, args.chrome)
    capture(page.read_text(), packed, args.chrome)
    from PIL import Image

    frames = sorted(reference.glob("*/*.png"))
    for p in frames:
        with Image.open(p) as a, Image.open(packed / p.relative_to(reference)) as b:
            assert a.size == b.size and a.tobytes() == b.tobytes(), "changed pixels in " + p.name
    report.update(
        selected=winner, byte_identical_resources=len(files), pixel_identical_frames=len(frames)
    )
    payloads = {
        "/baseline": gzip.compress((base / "index.html").read_bytes(), mtime=0),
        "/packed": gzip.compress(page.read_bytes(), mtime=0),
    }
    (out / "index.html.gz").write_bytes(payloads["/packed"])
    times = {key: [] for key in payloads}
    with serve(payloads) as origin:
        for order in [list(payloads), list(reversed(payloads)), list(payloads)]:
            for key in order:
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, _launch_chrome(
                    args.chrome, Path(tmp)
                ) as b:
                    b.call("Page.enable")
                    b.call("Network.enable")
                    b.call(
                        "Emulation.setDeviceMetricsOverride",
                        width=390,
                        height=844,
                        deviceScaleFactor=1,
                        mobile=True,
                    )
                    b.call(
                        "Network.emulateNetworkConditions",
                        offline=False,
                        latency=80,
                        downloadThroughput=1250000,
                        uploadThroughput=1250000,
                    )
                    b.call(
                        "Page.addScriptToEvaluateOnNewDocument",
                        source="""new MutationObserver((_,observer)=>{
                      if(document.querySelector('canvas')?.dataset.ready==='yes'){
                        window.districtReadyAt=performance.now();observer.disconnect();
                      }
                    }).observe(document,{subtree:true,attributes:true,attributeFilter:['data-ready']});""",
                    )
                    times[key].append(load_times(b, origin + key, len(payloads[key])))
                    assert not b.exceptions, b.exceptions
    report["http"] = {
        key: {
            "encoded_bytes": len(payloads[key]),
            "ready_ms": vals,
            "median_ready_ms": statistics.median(vals),
        }
        for key, vals in times.items()
    }
    report[
        "http_conditions"
    ] = "Three fresh Chromium profiles per page, 390x844, SwiftShader, 10 Mbit/s, 80 ms latency, localhost HTTP gzip."
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, _launch_chrome(
        args.chrome, Path(tmp)
    ) as b:
        b.call("Page.enable")
        b.call("Network.enable")
        b.call(
            "Network.emulateNetworkConditions",
            offline=True,
            latency=0,
            downloadThroughput=0,
            uploadThroughput=0,
        )
        report["offline_downloads_verified"] = verify_downloads(b, page, files)
        exercise(b, page.as_uri())
    report["offline_touch_walk_passed"] = True
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
