#!/usr/bin/env python3
"""Package Flint Neon Wake (Pure-Mojo WASM + Flint WebGPU v37) into a self-contained
static web bundle ready for Netlify / Vercel / Cloudflare Pages hosting.

Usage:
    python3 examples/neon_wake/package_web.py [--out /tmp/flint-neon-wake-dist]
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent

WEBGPU_SCRIPTS = (
    "sketch_wasm_math.js",
    "sketch_meshlets.js",
    "sketch_megabuffer.js",
    "sketch_visbuffer.js",
    "sketch_webgpu.js",
)

APP_FILES = (
    "index.html",
    "neon_wake_hud.js",
    "neon_wake.wasm",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Flint Neon Wake static WebGPU + Mojo WASM bundle")
    parser.add_argument("--out", default=str(SRC_DIR / "dist"), help="Output directory")
    parser.add_argument("--ws-url", default="", help="Optional external wss:// multiplayer server URL")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tools").mkdir(parents=True, exist_ok=True)

    for fname in APP_FILES:
        src = SRC_DIR / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src}. Run `python3 examples/neon_wake/build_wasm.py --simd128` first.")
        shutil.copy2(src, out / fname)

    for sname in WEBGPU_SCRIPTS:
        src = ROOT / "tools" / sname
        if not src.is_file():
            raise FileNotFoundError(f"Missing Flint WebGPU runtime file: {src}")
        shutil.copy2(src, out / "tools" / sname)

    # Inject optional external wss:// server endpoint when deployed to static CDN
    if args.ws_url:
        idx_path = out / "index.html"
        html = idx_path.read_text(encoding="utf-8")
        html = html.replace(
            'const wsProto = location.protocol === "https:" ? "wss:" : "ws:";\n          ws = new WebSocket(`${wsProto}//${location.host}/ws`);',
            f'ws = new WebSocket({args.ws_url!r});',
        )
        idx_path.write_text(html, encoding="utf-8")

    # Netlify / Cloudflare Pages headers for fast WASM streaming & caching
    (out / "_headers").write_text(
        "/*.wasm\n"
        "  Content-Type: application/wasm\n"
        "  Cache-Control: public, max-age=3600\n\n"
        "/tools/*.js\n"
        "  Content-Type: application/javascript; charset=utf-8\n"
        "  Cache-Control: public, max-age=3600\n",
        encoding="utf-8",
    )

    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint Neon Wake] Packaged self-contained WebGPU+WASM site -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
