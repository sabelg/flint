"""Publish the native mesh take as one offline-capable HTML file."""
import argparse
import base64
import html
import json
import os
import re
import tempfile
import zlib
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "destination", "entry"):
        parser.add_argument(key, type=Path)
    parser.add_argument("runtime", type=Path, nargs="?")
    parser.add_argument("--ui", type=Path)
    parser.add_argument("--hosted", action="store_true")
    args = parser.parse_args()
    source, destination, entry = args.source, args.destination, args.entry
    name = entry.parent.name if entry.stem == "main" else entry.stem
    title = html.escape(name.replace("_", " ").replace("-", " ").title())
    template = Path(__file__).with_suffix(".html").read_text()
    take = source.read_bytes()
    assets = []
    wasm = args.runtime.read_bytes() if args.runtime else b""
    # A guest can synchronously clone original texels on its first frame.
    # Preserve original resolution for that ABI even in a hosted package.
    if args.hosted and b"flint_clone_albedo_texture" not in wasm:
        from sketch_hosted import has_wasm_imports, split_assets
        # Clip skinning, morph weights and pointer hits depend on authored vertex
        # and triangle IDs. These guests can still refine their textures.
        take, assets = split_assets(take, destination, not has_wasm_imports(wasm))
    page = template.replace("@FLINT_SCENE@", base64.b64encode(zlib.compress(take)).decode("ascii"))
    page = page.replace("@FLINT_STREAMED_ASSETS@", json.dumps(assets, separators=(",", ":")))
    page = page.replace("@FLINT_TITLE@", title)
    if b"flint_crossfade_clip" in wasm:
        clips = Path(str(source) + ".clips").read_bytes()
        encoded = base64.b64encode(zlib.compress(clips)).decode("ascii")
        player = Path(__file__).with_name("sketch_clips.js").read_text()
        page = page.replace("<!-- FLINT_WASM_RUNTIME -->",
                            f'<script id="flint-clips" type="application/octet-stream">{encoded}</script>\n'
                            f'<script>{player}</script>\n<!-- FLINT_WASM_RUNTIME -->')
    if args.runtime:
        module = base64.b64encode(wasm).decode("ascii")
        adapter = "\n".join(Path(__file__).with_name(name).read_text() for name in
                            ("sketch_lights.js", "sketch_runtime.js"))
        page = page.replace("<!-- FLINT_WASM_RUNTIME -->",
                            f'<script id="flint-wasm" type="application/octet-stream">{module}</script>\n'
                            f'<script>{adapter}</script>')
    ui = args.ui or entry.with_suffix(".web.html")
    fragment = ui.read_text() if args.ui or ui.is_file() else ""
    ui_root = ui.parent.resolve()
    def embed_audio(match):
        samples = json.loads(match.group(2))
        if not isinstance(samples, dict):
            raise ValueError("flint-audio-bank must be a JSON object")
        bank = {}
        for key, path in samples.items():
            if not isinstance(path, str) or not path:
                raise ValueError(f"Invalid audio bank path for {key!r}")
            rel = Path(path)
            resolved = (ui_root / rel).resolve()
            if rel.is_absolute() or not resolved.is_relative_to(ui_root):
                raise ValueError(f"Audio bank path escapes UI directory: {path!r}")
            bank[key] = base64.b64encode(resolved.read_bytes()).decode("ascii")
        return match.group(1) + json.dumps(bank, separators=(",", ":")) + "</script>"
    fragment = re.sub(r'(<script type="application/json" id="flint-audio-bank">)(.*?)</script>',
                      embed_audio, fragment, flags=re.DOTALL)
    groups = "\n".join((Path(__file__).parent/name).read_text() for name in
                       ("sketch_geometry.js", "sketch_textures.js", "vendor/meshopt_reference.js", "sketch_glb.js", "sketch_models.js",
                        "sketch_groups.js", "sketch_shadows.js", "sketch_camera.js", "sketch_pick.js", "sketch_ray_queries.js", "sketch_draws.js", "sketch_walk.js", "sketch_edits.js", "sketch_embed_bridge.js"))
    if "createFlintSpatialAudio(" in fragment:
        groups += "\n" + Path(__file__).with_name("sketch_spatial_audio.js").read_text()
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
