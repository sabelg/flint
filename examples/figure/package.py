#!/usr/bin/env python3
"""Put a figure GLB into the browser viewer: `package.py MODEL.glb PAGE.json OUT.html [--report BUILD.json] [--link URL]`.

PAGE.json holds the name, the texts, the buttons and the framing. The report is what `flint figure build` prints;
it carries the camera shots of each clip. The model is embedded, so the page works as one file. `--link` loads it
from a URL instead.
"""
import argparse
import base64
import html
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("page", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--report", type=Path, help="The JSON that `flint figure build` printed, for the camera shots.")
    parser.add_argument("--link", help="Load the model from this URL instead of embedding it.")
    args = parser.parse_args()
    data = args.model.read_bytes()
    if data[:4] != b"glTF":
        parser.error(f"{args.model} is not a GLB file")
    settings = json.loads(args.page.read_text(encoding="utf-8"))
    texts = {key: html.escape(settings[key]) for key in ("title", "name", "text", "label", "search")}
    report = json.loads(args.report.read_text(encoding="utf-8")) if args.report else {"shots": []}
    settings["shots"] = {clip["clip"]: clip["rows"] for clip in report["shots"]}
    for key in ("title", "text", "label", "search"):
        del settings[key]
    texts["model"] = (args.link or "data:model/gltf-binary;base64," + base64.b64encode(data).decode()).replace('"', "%22")
    texts["page"] = json.dumps(settings, ensure_ascii=False).replace("<", "\\u003c")
    page = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    for key, value in texts.items():
        mark = f"@@{key.upper()}@@"
        if mark not in page:
            parser.error(f"viewer.html must contain {mark}")
        page = page.replace(mark, value)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"{args.out} {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
