"""Publish Plate and Gate with both compilers and check its live WebGL frames in two browsers."""
import argparse
import base64
from contextlib import chdir
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import flint_cli

sys.path.insert(0, str(ROOT / "tests/e2e_creative_3d/common"))
from web_runtime_check import chrome, firefox_session


def drive(evaluate, send):
    evaluate("void start().then(result=>window.parity=result, error=>window.parity={error:String(error)})")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        state = evaluate("({result:window.parity||null,input:window.inputRequest||null})")
        if state["result"] is not None:
            if "error" in state["result"]:
                raise ValueError(state["result"]["error"])
            return state["result"]
        if state["input"]:
            send(state["input"])
            evaluate("window.inputDelivered()")
        else:
            time.sleep(.05)
    raise TimeoutError("Timed out replaying the published sketch")


def compare_pages(out):
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(out))) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/index.html"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with chdir(tmp), chrome(os.environ.get("FLINT_BROWSER") or shutil.which("google-chrome") or shutil.which("chromium")) as api:
                    api.call("Page.navigate", url=url)
                    for _ in range(200):
                        if api.evaluate("typeof start==='function' && document.readyState==='complete'"):
                            break
                        time.sleep(.05)

                    def chrome_input(req):
                        if req["input"] == "keyboard":
                            api.call("Input.dispatchKeyEvent", type="keyDown" if req["down"] else "keyUp",
                                     key=" ", code="Space", windowsVirtualKeyCode=32)
                        else:
                            api.call("Input.dispatchMouseEvent", type="mousePressed" if req["down"] else "mouseReleased",
                                     x=req["x"], y=req["y"], button="left", buttons=int(req["down"]), clickCount=1)

                    chromium = drive(api.evaluate, chrome_input)
            with firefox_session(url) as command:
                def firefox_input(req):
                    if req["input"] == "keyboard":
                        source = {"type":"key","id":"keyboard","actions":[
                            {"type":"keyDown" if req["down"] else "keyUp","value":" "}]}
                    else:
                        actions = []
                        if req["down"]:
                            actions.append({"type":"pointerMove","x":req["x"],"y":req["y"],"duration":0})
                        actions.append({"type":"pointerDown" if req["down"] else "pointerUp","button":0})
                        source = {"type":"pointer","id":"mouse","parameters":{"pointerType":"mouse"},"actions":actions}
                    command("actions", {"actions":[source]})

                def evaluate(expression):
                    return command("execute/sync", {"script":"return " + expression, "args":[]})

                firefox = drive(evaluate, firefox_input)
        finally:
            server.shutdown()
    return {"chrome":chromium, "firefox":firefox}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scene-page", type=Path, help="Use the shared Plate and Gate scene captured by the Linux sketch host.")
    args = parser.parse_args()
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = ROOT / "examples/sketches/learn/plate_gate"
    pinned, _ = flint_cli._resolve_mojo_env()
    direct = Path(os.environ.get("FLINT_WASM32_MOJO", ROOT / "build/wasm32-sdk/mojo")).resolve(strict=True)
    env = os.environ.copy()
    env.pop("FLINT_MOJO_WASM_TARGET", None)
    env["FLINT_WASM32_MOJO"] = str(direct)
    scene = None
    if args.scene_page:
        captured = args.scene_page.read_text()
        scene = out / "plate-gate.bin"
        take = re.search(r'<script[^>]+id="take"[^>]*>([^<]+)</script>', captured)
        meta = re.search(r'<script[^>]+id="flint-meta"[^>]*>(.*?)</script>', captured, re.DOTALL)
        if not take or not meta:
            raise ValueError("Missing scene or metadata in the captured sketch")
        scene.write_bytes(zlib.decompress(base64.b64decode("".join(take[1].split()), validate=True)))
        Path(str(scene) + ".meta.json").write_text(json.dumps(json.loads(meta[1])))
    modules = {}
    for name in ("pinned", "direct"):
        target = out / name
        flags = ["--pinned-wasm32"] if name == "pinned" else []
        if scene:
            target.mkdir(exist_ok=True)
            wasm = target / "behavior.wasm"
            subprocess.run([sys.executable, ROOT / "tools/sketch_wasm.py", *flags, pinned,
                            project / "behavior.mojo", wasm], env=env, check=True)
            subprocess.run([sys.executable, ROOT / "tools/sketch_web.py", scene, target / "index.html",
                            project / "main.mojo", wasm, "--hosted"], env=env, check=True)
        else:
            subprocess.run([sys.executable, ROOT / "tools/flint_cli.py", "publish", "web", "--project", project,
                            "--out", target, *flags], env=env, check=True)
        subprocess.run([sys.executable, ROOT / "tools/sketch_wasm.py", *flags, pinned,
                        HERE / "callback_storage_probe.mojo", out / (name + "-storage.wasm")], env=env, check=True)
        embedded = re.search(r'<script[^>]+id="flint-wasm"[^>]*>([^<]+)</script>', (target / "index.html").read_text())
        if not embedded:
            raise ValueError(f"Missing published {name} callback")
        modules[name] = hashlib.sha256(base64.b64decode(embedded[1])).hexdigest()
    if modules["direct"] == modules["pinned"]:
        raise ValueError("Both publications contain the same callback binary")
    # Check the identity of the modules that will actually run in the browsers.
    # An accidental fallback in the default path must fail this comparison.
    for name, flags, compiler in (("direct", ["--direct-wasm32"], direct), ("pinned", [], pinned)):
        check = out / (name + "-selection.wasm")
        check_env = env.copy()
        if name == "pinned":
            check_env["FLINT_WASM32_MOJO"] = str(out / "absent-sdk" / "mojo")
        subprocess.run([sys.executable, ROOT / "tools/sketch_wasm.py", *flags, compiler,
                        project / "behavior.mojo", check], env=check_env, check=True)
        if hashlib.sha256(check.read_bytes()).hexdigest() != modules[name]:
            raise ValueError(f"Compiler selection differs from the published {name} callback")
    shutil.copyfile(ROOT / "tools/sketch_wasm_math.js", out / "sketch_wasm_math.js")
    shutil.copyfile(HERE / "callback_parity.html", out / "index.html")
    results = compare_pages(out)
    if results["chrome"]["storage"] != results["firefox"]["storage"]:
        raise ValueError("Callback storage differs between browsers")
    report = {"callbackSha256": modules, "browsers": results,
              "verifiedSelection": {"default": "direct", "missingSdk": "pinned", "explicitPinned": "pinned"}}
    if scene:
        report["sceneSha256"] = hashlib.sha256(scene.read_bytes()).hexdigest()
    report["behaviorSha256"] = hashlib.sha256((project / "behavior.mojo").read_bytes()).hexdigest()
    report["host"] = {"system": os.uname().sysname, "machine": os.uname().machine}
    (out / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified keyboard, mouse, storage and frame parity in both browsers. {out / 'parity.json'}")


if __name__ == "__main__":
    main()
