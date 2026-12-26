#!/usr/bin/env python3
"""Put a figure GLB into the browser viewer: `package.py MODEL.glb OUT.html [--link URL]`.

The model is embedded, so the page works as one file. `--link` loads it from a URL instead.
"""
import argparse
import base64
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--link", help="Load the model from this URL instead of embedding it.")
    args = parser.parse_args()
    data = args.model.read_bytes()
    if data[:4] != b"glTF":
        parser.error(f"{args.model} is not a GLB file")
    source = args.link or "data:model/gltf-binary;base64," + base64.b64encode(data).decode()
    page = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    if page.count("@@MODEL@@") != 1:
        parser.error("viewer.html must contain @@MODEL@@ once")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page.replace("@@MODEL@@", source.replace('"', "%22")), encoding="utf-8")
    print(f"{args.out} {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
