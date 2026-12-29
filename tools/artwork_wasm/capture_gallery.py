"""Record original math inputs and outputs from the standalone gallery renderers."""
import argparse
import contextlib
import functools
import http.server
import json
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

from native_scene import HERE, build_template, pack_segment
sys.path.insert(0, str(HERE.parents[1] / "tests/e2e_creative_3d/common"))
from web_runtime_check import chrome

ROOT = HERE.parents[1]
CASES = [
    ("Oxford District", "examples/art_gallery/oxford-district/index.html", "flintModelProduct", 0),
    ("Swamp Forest", "examples/sketches/swamp_forest/web/index.html", "mat4Mul", 0),
    ("Yokohama Bay", "examples/art_gallery/yokohama-bay/index.html", "cr", 1),
    ("DeepSong", "examples/art_gallery/deepsong.html", None, 2),
]


class RecordingServer(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        rel = str(path.relative_to(ROOT))
        case = next((r for r in CASES if r[1] == rel and r[2]), None)
        if case:
            name = case[2]
            s = path.read_text()
            key = "function " + name + "("
            if s.count(key) != 1:
                self.send_error(422, "Original function missing")
                return
            emit = "[...args[0],...args[1],...result]" if case[3] == 0 else "[...args,result]"
            s = s.replace(key, f"""function {name}(...args){{
              const result=recorded_{name}(...args);
              if(artSamples.length<128)artSamples.push({emit});
              return result;
            }}
            function recorded_{name}(""")
        elif rel == "examples/art_gallery/deepsong-assets/terrain.mjs":
            s = path.read_text().replace("const k=.86+seed*.20;",
                "const k=.86+seed*.20; if(artSamples.length<128)artSamples.push([x,y,z,k]);")
        else:
            return super().do_GET()
        body = s.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/javascript" if path.suffix == ".mjs" else "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    output = cli.parse_args().output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    template = output / "gallery-template.wasm"
    build_template(template, "gallery_math.mojo", "check_samples")
    manifest = output / "gallery.json"
    result = {}
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(RecordingServer, directory=ROOT)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for name, page, function, kind in CASES:
            try:
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.chdir(tmp), chrome("google-chrome", hardware=True) as api:
                    api.call("Page.enable")
                    api.call("Page.addScriptToEvaluateOnNewDocument", source="globalThis.artSamples=[]")
                    api.call("Page.navigate", url=f"http://127.0.0.1:{server.server_port}/{page}")
                    deadline = time.monotonic() + 15
                    while not api.evaluate("globalThis.artSamples?.length"):
                        if time.monotonic() > deadline:
                            raise ValueError("No math samples recorded")
                        time.sleep(.1)
                    time.sleep(.2)
                    rows = api.evaluate("artSamples")
                width = (48, 6, 4)[kind]
                data = struct.pack("<ii", len(rows), kind)
                data += b"".join(struct.pack(f"<{width}d", *row) for row in rows)
                path = output / (name.lower().replace(" ", "-") + "-math.wasm")
                path.write_bytes(pack_segment(template.read_bytes(), data))
                result[name] = {"module": path.name, "expected": len(rows), "kernel": function or "voxel tint"}
            except Exception as error:
                result[name] = {"error": str(error)}
            print(name, result[name], flush=True)
            manifest.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
