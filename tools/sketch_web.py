"""Publish the native mesh take as one offline-capable HTML file."""
import argparse
import base64
import html
import os
import tempfile
import zlib
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "destination", "entry"):
        parser.add_argument(key, type=Path)
    parser.add_argument("runtime", type=Path, nargs="?")
    parser.add_argument("--ui", type=Path)
    args = parser.parse_args()
    source, destination, entry = args.source, args.destination, args.entry
    name = entry.parent.name if entry.stem == "main" else entry.stem
    title = html.escape(name.replace("_", " ").replace("-", " ").title())
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace("@FLINT_SCENE@", base64.b64encode(zlib.compress(source.read_bytes())).decode("ascii"))
    page = page.replace("@FLINT_TITLE@", title)
    if args.runtime:
        module = base64.b64encode(args.runtime.read_bytes()).decode("ascii")
        adapter = "\n".join(Path(__file__).with_name(name).read_text() for name in
                            ("sketch_geometry.js", "sketch_lights.js", "sketch_camera.js", "sketch_pick.js",
                             "sketch_textures.js", "sketch_shadows.js", "sketch_runtime.js"))
        page = page.replace("<!-- FLINT_WASM_RUNTIME -->",
                            f'<script id="flint-wasm" type="application/octet-stream">{module}</script>\n'
                            f'<script>{adapter}</script>')
    ui = args.ui or entry.with_suffix(".web.html")
    fragment = ui.read_text() if args.ui or ui.is_file() else ""
    groups = Path(__file__).with_name("sketch_groups.js").read_text()
    page = page.replace("<!-- FLINT_PRESENTATION -->", f"<script>{groups}</script>\n{fragment}", 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(page)
        temp.chmod(0o644)
        os.replace(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"[Flint Sketch] Browser preview written to {destination}")

if __name__ == "__main__":
    main()
