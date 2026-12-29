"""Capture one complete camera frustum pass per Stage3D browser export."""
import argparse
import base64
import contextlib
import functools
import http.server
import json
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

from native_scene import HERE, build_template, pack
sys.path.insert(0, str(HERE.parents[1] / "tests/e2e_creative_3d/common"))
from web_runtime_check import chrome


# The diagnostic copy evaluates the production JS reference and records the
# exact inputs. This hook does not run during native interpreter/JIT timing.
CAPTURE = """
          if (!globalThis.artCapture && draws.length) {
            const planes=flintClipPlanes(cameraEye,forward,right,up,tanHalfFov,aspect,halfHeight,farPlane);
            const rows=[];
            for(const draw of draws){
              const mesh=geometry[draw.id], m=draw.matrix;
              if(!mesh?.source?.positions?.length) continue;
              const box=ART_BOUNDS(mesh);
              const visible=planner.visible(planes,mesh,m);
              rows.push([...box.center,...box.extent,m[0],m[1],m[2],m[4],m[5],m[6],
                m[8],m[9],m[10],m[12],m[13],m[14],Number(visible)]);
            }
            if(rows.length)globalThis.artCapture={planes:planes.flat(),rows,
              considered:draws.length,cullingConfigured:presentation?.frustumCulling!==false};
          }
"""
class CaptureServer(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if path.suffix != ".html" or not path.is_file():
            return super().do_GET()
        source = path.read_text()
        # Both the bounds cache and draw planner live inside the runtime closure.
        key = "function flintMeshBounds(mesh) {"
        source = source.replace(key,"globalThis.artMeshBounds=flintMeshBounds;\n"+key,1)
        mark = "displayed = draws;"
        if mark not in source:
            self.send_error(422,"Viewer has no draw-list hook")
            return
        source = source.replace(mark,mark+CAPTURE.replace("ART_BOUNDS","globalThis.artMeshBounds"),1)
        data = source.encode()
        self.send_response(200)
        self.send_header("Content-Type","text/html")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def capture_frame(url):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.chdir(tmp), chrome("google-chrome", hardware=True) as api:
        api.call("Emulation.setDeviceMetricsOverride", width=800, height=450, deviceScaleFactor=1, mobile=False)
        api.call("Page.navigate", url=url)
        deadline = time.monotonic() + 24
        while not api.evaluate("!!globalThis.artCapture"):
            if time.monotonic() > deadline:
                raise ValueError(str(api.evaluate("[document.title, document.querySelector('#error')?.textContent]")))
            time.sleep(.05)
        return api.evaluate("globalThis.artCapture")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gallery", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("pages", nargs="*")
    args = cli.parse_args()
    gallery = args.gallery.resolve()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    template = output / "template.wasm"
    build_template(template)
    wasm = template.read_bytes()
    manifest = output / "scenes.json"
    scenes = json.loads(manifest.read_text()) if manifest.exists() else {}
    pages = args.pages or [p.name for p in sorted(gallery.glob("*.html")) if 'id="take"' in p.read_text()]
    handler = functools.partial(CaptureServer, directory=gallery)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for page in pages:
            try:
                url = f"http://127.0.0.1:{server.server_port}/{quote(page)}?flintBackend=webgl2&flintArtMath=js"
                data = capture_frame(url)
                callback = re.search(r'<script\b[^>]*\bid="flint-wasm"[^>]*>([^<]+)</script>',
                                     (gallery / page).read_text())
                if callback:
                    callbacks = output / "callbacks"
                    callbacks.mkdir(exist_ok=True)
                    (callbacks / (Path(page).stem + ".wasm")).write_bytes(base64.b64decode(callback[1]))
                name = page.replace("/", "-").removesuffix(".html")
                rows = data.pop("rows")
                path = output / (name + ".wasm")
                path.write_bytes(pack(wasm, data.pop("planes"), rows))
                scenes[page] = dict(**data, module=path.name, bounds=len(rows),
                                    expected=sum(int(row[-1]) for row in rows))
            except Exception as exc:
                scenes[page] = {"error": str(exc)}
            manifest.write_text(json.dumps(scenes, indent=2) + "\n")
            print(page, scenes[page], flush=True)


if __name__ == "__main__":
    main()
