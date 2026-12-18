#!/usr/bin/env python3
"""Package Flint Nature Villa 13 (Pure-Mojo WASM + Flint WebGPU v37) into a self-contained
static bundle (< 0.6 MB total vs > 66.7 MB Three.js Nature Villa 13!) ready for Netlify.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent

WEBGPU_SCRIPTS = (
    "sketch_wasm_math.js",
    "sketch_stream.js",
    "sketch_meshlets.js",
    "sketch_megabuffer.js",
    "sketch_visbuffer.js",
    "sketch_webgpu.js",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Flint Nature Villa 13 static WebGPU + Mojo WASM bundle")
    parser.add_argument("--out", default=str(SRC_DIR / "dist"))
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tools").mkdir(parents=True, exist_ok=True)

    for f in ("index.html", "nature_villa.wasm"):
        src = SRC_DIR / f
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src}. Run `python3 examples/nature_villa/build_wasm.py --simd128` first.")
        shutil.copy2(src, out / f)

    for s in WEBGPU_SCRIPTS:
        shutil.copy2(ROOT / "tools" / s, out / "tools" / s)

    (out / "_headers").write_text(
        "/*.wasm\n"
        "  Content-Type: application/wasm\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n\n"
        "/tools/*.js\n"
        "  Content-Type: application/javascript; charset=utf-8\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n",
        encoding="utf-8",
    )
    (out / "netlify.toml").write_text('[build]\n  publish = "."\n', encoding="utf-8")

    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint Nature Villa 13] Packaged self-contained WebGPU+WASM site -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
