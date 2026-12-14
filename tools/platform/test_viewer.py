"""Run a cross-origin SDK smoke with a real job, using only a scoped viewer URL in the page."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright

from .client import Flint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("project")
    p.add_argument("job")
    args = p.parse_args()
    origin = os.environ["FLINT_URL"].rstrip("/")
    c = Flint(origin, Path(os.environ["FLINT_KEY_FILE"]).read_text().strip())
    ticket = c.request(f"/v1/projects/{args.project}/jobs/{args.job}/viewer-ticket", {})
    viewer = urljoin(origin, ticket["viewer"])

    class Demo(BaseHTTPRequestHandler):
        def do_GET(self):
            html = f"""<!doctype html><title>Flint SDK control</title><flint-viewer id="stage"></flint-viewer>
            <script src="{origin}/sdk/v1/flint-viewer.js"></script><script>
            stage.addEventListener('flint-ready',()=>{{document.body.dataset.ready='yes';stage.frame();stage.setPose(.5)}});
            stage.src={json.dumps(viewer)};</script>""".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Demo)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=os.environ.get("CHROME_BIN", "/usr/bin/google-chrome"),
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.wait_for_selector(
                "body[data-ready=yes]", state="attached", timeout=30000
            )
            if errors:
                raise RuntimeError(errors)
            print("Cross-origin component, ready event and camera/pose commands passed")
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
