#!/usr/bin/env python3
"""Package Flint PathTracer static WebGPU assets into dist/ with netlify.toml."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


REQUIRED_ASSETS = (
    "index.html",
    "scenes.js",
    "shaders.js",
    "app.js",
)

NETLIFY_TOML = """# Flint PathTracer — Netlify Static Deployment Configuration
[build]
  publish = "."

[[headers]]
  for = "/*"
  [headers.values]
    X-Content-Type-Options = "nosniff"
    Referrer-Policy = "strict-origin-when-cross-origin"
    Cross-Origin-Opener-Policy = "same-origin"
    Cross-Origin-Embedder-Policy = "credentialless"

[[headers]]
  for = "/*.js"
  [headers.values]
    Cache-Control = "public, max-age=3600, must-revalidate"

[[headers]]
  for = "/index.html"
  [headers.values]
    Cache-Control = "public, max-age=0, must-revalidate"

[[redirects]]
  from = "/*"
  to = "/index.html"
  status = 200
"""


def main() -> int:
    app_dir = Path(__file__).resolve().parent
    dist_dir = app_dir / "dist"

    missing = [name for name in REQUIRED_ASSETS if not (app_dir / name).is_file()]
    if missing:
        print(
            f"[package_web] ERROR: missing required asset(s): {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    print(f"[package_web] Packaging Flint PathTracer -> {dist_dir}")
    for name in REQUIRED_ASSETS:
        src = app_dir / name
        dst = dist_dir / name
        shutil.copy2(src, dst)
        size = dst.stat().st_size
        total_bytes += size
        print(f"  + {name:<14} {size:>9,d} bytes")

    netlify_path = dist_dir / "netlify.toml"
    netlify_path.write_text(NETLIFY_TOML, encoding="utf-8")
    netlify_size = netlify_path.stat().st_size
    total_bytes += netlify_size
    print(f"  + {'netlify.toml':<14} {netlify_size:>9,d} bytes")

    print(
        f"[package_web] Done: {len(REQUIRED_ASSETS) + 1} files, {total_bytes:,d} bytes total."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
