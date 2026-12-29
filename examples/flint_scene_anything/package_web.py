#!/usr/bin/env python3
"""Package Flint Scene-Anything static WebGPU + Pure-Mojo WASM bundle for Netlify."""

from __future__ import annotations

import argparse
import pathlib
import shutil

FILES = [
    "index.html",
    "app.js",
    "scene_anything_webgpu.js",
    "flint_scene_anything.wasm",
]

HEADERS = """/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer-when-downgrade

/*.wasm
  Content-Type: application/wasm
  Cache-Control: public, max-age=31536000, immutable
"""

NETLIFY_TOML = """[build]
  publish = "."
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/flint_scene_anything/dist")
    args = ap.parse_args()

    here = pathlib.Path(__file__).resolve().parent
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    total = 0
    for name in FILES:
        src = here / name
        if not src.exists():
            raise FileNotFoundError(f"Missing required bundle file: {src}")
        shutil.copy2(src, out / name)
        total += src.stat().st_size

    (out / "_headers").write_text(HEADERS, encoding="utf-8")
    (out / "netlify.toml").write_text(NETLIFY_TOML, encoding="utf-8")
    print(f"[Flint Scene-Anything] Packaged static WebGPU+WASM bundle -> {out} ({total / 1024.0:.1f} KiB total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
