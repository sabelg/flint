"""Inspect a freestanding sketch and exercise its pixels using Chrome's debugging pipe."""
import base64
import contextlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import select
import socket
import struct
import subprocess
import sys
import time
import zlib
from urllib.error import URLError
from urllib.request import Request, urlopen

from png_inspect import decode_and_validate_png


@contextlib.contextmanager
def firefox_session(url):
    """Open a real Firefox page and yield a session-relative WebDriver command."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    def command(path, body=None, method=None):
        req = Request(f"http://127.0.0.1:{port}/" + path, method=method,
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as response:
            return json.load(response)["value"]
    proc = subprocess.Popen(["geckodriver", "--port", str(port)], stdout=subprocess.DEVNULL)
    session = None
    try:
        for _ in range(100):
            try:
                if command("status")["ready"]:
                    break
            except URLError:
                time.sleep(.1)
        options = {"args": ["-headless"]}
        if os.environ.get("FLINT_FIREFOX_SOFTWARE_GL") == "1":
            # Xvfb supplies the display. Allow Firefox to use Mesa's CPU renderer.
            options = {"args": [], "prefs": {"webgl.force-enabled": True, "webgl.forbid-software": False}}
        if os.environ.get("FLINT_FIREFOX"):
            options["binary"] = os.environ["FLINT_FIREFOX"]
        session = "session/" + command("session", {"capabilities": {"alwaysMatch": {
            "browserName": "firefox", "moz:firefoxOptions": options}}})["sessionId"]
        command(session + "/timeouts", {"script": 110000})
        command(session + "/url", {"url": url})
        yield lambda path, body=None: command(session + "/" + path, body)
    finally:
        try:
            if session:
                command(session, method="DELETE")
        finally:
            try:
                proc.terminate()
            except PermissionError:
                # Ubuntu confines the Snap driver. Signal our child under its own profile.
                subprocess.run(["snap", "run", "--shell", "firefox.geckodriver",
                                "-c", 'kill -TERM "$1"', "sh", str(proc.pid)], check=True)
            proc.wait()


def firefox_run(url, expression):
    with firefox_session(url) as command:
        result = command("execute/async", {"script": "const done=arguments[0];(" + expression +
                         ").then(done,e=>done({error:String(e)}));", "args": []})
        if "error" in result:
            raise RuntimeError(result["error"])
        return result


def check_export(page):
    html = page.read_text()
    def script(name):
        match = re.search(r'<script\b[^>]*\bid=["\']' + name + r'["\'][^>]*>(.*?)</script>', html, re.S)
        assert match, f"{name} missing from {page}"
        return base64.b64decode("".join(match[1].split()), validate=True)
    scene = zlib.decompress(script("take"))
    version, fps, frames = struct.unpack_from("<III", scene)
    assert version >= 2 and fps > 0 and frames == 1, (version, fps, frames)
    # Walk the actual WebAssembly export and code sections, even on CI without Chrome.
    module = BytesIO(script("flint-wasm"))
    assert module.read(8) == b"\0asm\1\0\0\0"
    def unsigned(stream):
        value = 0
        for shift in range(0, 35, 7):
            byte = stream.read(1)
            assert byte, "truncated Wasm integer"
            value |= (byte[0] & 0x7f) << shift
            if not byte[0] & 0x80:
                return value
        raise ValueError("invalid Wasm integer")

    frame_export = False
    code_bodies = 0
    while section_id := module.read(1):
        size = unsigned(module)
        raw = module.read(size)
        assert len(raw) == size, "truncated Wasm section"
        section = BytesIO(raw)
        if section_id == b"\x07":
            for _ in range(unsigned(section)):
                name = section.read(unsigned(section))
                kind = section.read(1)
                unsigned(section)
                frame_export |= name == b"flint_frame" and kind == b"\0"
        elif section_id == b"\x0a":
            code_bodies = unsigned(section)
    assert frame_export and code_bodies > 0, "expected an exported Wasm frame function and code"


class DevTools:
    def __init__(self, requests, responses):
        self.requests = requests
        self.responses = responses
        self.buffer = bytearray()
        self.seq = 0
        self.session = None
        self.resource_urls = set()

    def call(self, method, *, response_timeout=20, **params):
        self.seq += 1
        request = {"id": self.seq, "method": method, "params": params}
        if self.session:
            request["sessionId"] = self.session
        self.requests.write(json.dumps(request).encode() + b"\0")
        deadline = time.monotonic() + response_timeout
        while True:
            while b"\0" not in self.buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([self.responses], [], [], remaining)[0]:
                    raise TimeoutError(method)
                chunk = os.read(self.responses, 65536)
                if not chunk:
                    raise RuntimeError(f"Chrome closed the debugging pipe during {method}")
                self.buffer.extend(chunk)
            raw, _, self.buffer = self.buffer.partition(b"\0")
            msg = json.loads(raw)
            if msg.get("method") == "Network.requestWillBeSent":
                url = msg["params"]["request"]["url"]
                if url.startswith(("http:", "https:", "file:")):
                    self.resource_urls.add(url)
            elif msg.get("method") == "Network.webSocketCreated":
                self.resource_urls.add(msg["params"]["url"])
            if msg.get("id") == self.seq:
                if "error" in msg:
                    raise RuntimeError((method, msg["error"]))
                return msg["result"]

    def evaluate(self, expression, *, response_timeout=20):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True, response_timeout=response_timeout)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")


@contextlib.contextmanager
def chrome(executable, *, hardware=False, extra_args=()):
    child_read, write_fd = os.pipe()
    read_fd, child_write = os.pipe()
    with os.fdopen(write_fd, "wb", buffering=0) as requests, os.fdopen(read_fd, "rb", buffering=0) as responses, open("chrome.log", "wb") as log:
        # Chrome expects fd 3 for requests and fd 4 for replies. dup in the child
        # so pytest, CI and callers are free to use those numbers in the parent.
        command = [
            "bash", "-c", f'exec 3<&{child_read} 4>&{child_write}; exec "$@"', "_",
            executable, "--headless", "--no-sandbox", "--disable-dev-shm-usage",
            "--disable-background-networking", "--no-first-run", "--remote-debugging-pipe",
            *(["--enable-gpu", "--ignore-gpu-blocklist", "--disable-software-rasterizer", "--use-angle=gl"]
              if hardware else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]),
            *extra_args, f"--user-data-dir={Path('chrome-profile').resolve()}", "about:blank",
        ]
        try:
            proc = subprocess.Popen(command, stdout=log, stderr=log, pass_fds=(child_read, child_write))
        finally:
            os.close(child_read)
            os.close(child_write)
        try:
            api = DevTools(requests, responses.fileno())
            target = api.call("Target.createTarget", url="about:blank")["targetId"]
            api.session = api.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
            yield api
        except Exception:
            log.flush()
            print(Path("chrome.log").read_text(errors="replace")[-10000:], file=sys.stderr)
            raise
        finally:
            # Let Chrome flush its profile and stop its helpers before the caller
            # removes the temporary directory (particularly on macOS).
            if proc.poll() is None:
                api.session = None
                with contextlib.suppress(OSError, RuntimeError, TimeoutError):
                    api.call("Browser.close")
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def two_colored_boxes(api, channel):
    """Return the x centers of both colored silhouettes along the middle of the canvas."""
    reply = api.call("Page.captureScreenshot", format="png", clip={"x": 0, "y": 175, "width": 640, "height": 10, "scale": 1})
    path = Path("swatch.png")
    path.write_bytes(base64.b64decode(reply["data"]))
    shot = decode_and_validate_png(str(path))
    w, h, rgba = shot["width"], shot["height"], shot["rgba"]
    runs = []
    for x in range(w):
        pos = 4 * ((h // 2) * w + x)
        rgb = rgba[pos:pos + 3]
        if rgb[channel] < 50 or any(rgb[channel] < rgb[k] + 28 for k in range(3) if k != channel):
            continue
        if not runs or x > runs[-1][-1] + 1:
            runs.append([x, x])
        else:
            runs[-1][-1] = x
    return [(left + right) / 2 for left, right in runs if right - left >= 14]


def exercise(page, browser):
    with chrome(browser) as api:
        api.call("Page.enable")
        api.call("Network.enable")
        api.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
        api.call("Emulation.setDeviceMetricsOverride", width=640, height=360, deviceScaleFactor=1, mobile=False)
        api.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
        # This check samples two silhouettes and sends pointer input to the canvas.
        # The optional tweak panel covers the right-hand silhouette at this viewport.
        url = page.resolve().as_uri() + "?tweaks=hidden"
        api.call("Page.navigate", url=url)

        def rendered(channel):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                error = api.evaluate('document.querySelector("#error")?.textContent')
                assert not error, error
                boxes = two_colored_boxes(api, channel)
                if len(boxes) == 2:
                    return boxes
                time.sleep(0.1)
            raise AssertionError(f"expected two {['red','green','blue'][channel]} boxes, got {boxes}")

        def mouse(kind, x, y):
            down = kind == "mousePressed"
            api.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="none" if kind == "mouseMoved" else "left",
                     buttons=int(down), clickCount=0 if kind == "mouseMoved" else 1)

        def click(x, y):
            mouse("mouseMoved", x, y)
            mouse("mousePressed", x, y)
            mouse("mouseReleased", x, y)

        def key(kind):
            api.call("Input.dispatchKeyEvent", type=kind, key="b", code="KeyB", windowsVirtualKeyCode=66, nativeVirtualKeyCode=66)

        def frames():
            api.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(done))))")

        green = rendered(1)
        assert api.evaluate('''WebAssembly.validate(Uint8Array.from(atob(document.querySelector("#flint-wasm").textContent), c => c.charCodeAt(0)))''')
        button = api.evaluate("(() => {const r=document.querySelector('#play').getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]})()")
        click(*button)
        assert api.evaluate("document.querySelector('#play').textContent") == "Play"
        # This branch in the authored code responds even when dt is zero.
        mouse("mousePressed", 500, 80)
        frames()
        assert two_colored_boxes(api, 1) == green, "callback advanced while paused"
        mouse("mouseReleased", 500, 80)
        click(*button)
        assert api.evaluate("document.querySelector('#play').textContent") == "Pause"
        click(100, 260)
        key("keyDown")
        blue = rendered(2)
        key("keyUp")
        frames()
        assert two_colored_boxes(api, 2) == blue, "Wasm state must retain the key selection"
        mouse("mouseMoved", 500, 80)
        frames()
        assert two_colored_boxes(api, 2) == blue, "hover must not count as a press"
        mouse("mousePressed", 100, 260)
        frames()
        assert two_colored_boxes(api, 2) == blue, "the lower-left press must be ignored"
        mouse("mouseReleased", 100, 260)
        mouse("mousePressed", 500, 80)
        red = rendered(0)
        mouse("mouseReleased", 500, 80)
        frames()
        assert two_colored_boxes(api, 0) == red, "Wasm state must retain the pointer selection"
        assert all(abs(a-b) > 45 for a, b in zip(blue, red)), (blue, red)
        # A checked array access in the callback traps without native stderr.
        api.call("Input.dispatchKeyEvent", type="keyDown", key="x", code="KeyX", windowsVirtualKeyCode=88)
        frames()
        assert api.evaluate('document.querySelector("#error").textContent.startsWith("The sketch stopped.")')
        assert api.evaluate('document.querySelector("#play").disabled')
        assert api.resource_urls == {url}, api.resource_urls


if __name__ == "__main__":
    artifact = Path(sys.argv[1])
    if len(sys.argv) == 2:
        check_export(artifact)
    else:
        exercise(artifact, sys.argv[2])
