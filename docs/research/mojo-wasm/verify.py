"""Run the built terrain corpus in Chrome and Firefox and save machine-readable reports."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/e2e_creative_3d/common"))
from web_runtime_check import chrome, firefox_run


def verify(directory, page="index.html", expression="start()"):
    directory = directory.resolve()
    with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0),
            partial(SimpleHTTPRequestHandler, directory=str(directory))) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/{page}"
        previous = Path.cwd()
        try:
            os.chdir(temp)
            with chrome(shutil.which("google-chrome") or shutil.which("chromium")) as api:
                api.call("Page.navigate", url=url)
                for _ in range(100):
                    if api.evaluate("document.readyState==='complete' && location.href!=='about:blank'"):
                        break
                    time.sleep(.05)
                # Poll to allow expensive corpora to exceed the individual DevTools deadline.
                api.evaluate("window.testResult=null;(" + expression +
                             ").then(r=>testResult=r,e=>testResult={error:String(e)});true")
                for _ in range(1100):
                    report = api.evaluate("window.testResult")
                    if report is not None:
                        break
                    time.sleep(.1)
                if not report or "error" in report:
                    raise RuntimeError(report)
                (directory / "chrome.json").write_text(json.dumps(report, indent=2)+"\n")
            report = firefox_run(url, expression)
            (directory / "firefox.json").write_text(json.dumps(report, indent=2)+"\n")
        finally:
            os.chdir(previous)
            server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
