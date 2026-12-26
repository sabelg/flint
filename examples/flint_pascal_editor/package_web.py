#!/usr/bin/env python3
"""Package Flint Pascal Scan-to-BIM WebGPU + Mojo WASM Editor for Netlify deployment."""

import argparse
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Flint Pascal Scan-to-BIM static site")
    parser.add_argument("--out", default=str(SRC / "dist"))
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for fname in ("index.html", "app.js", "webgpu_renderer.js", "plan2d_renderer.js", "nature_audio.js", "flint_pascal.wasm"):
        src_file = SRC / fname
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing {src_file}")
        shutil.copy2(src_file, out / fname)

    (out / "_headers").write_text(
        "/*.wasm\n"
        "  Content-Type: application/wasm\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n\n"
        "/*.js\n"
        "  Content-Type: application/javascript; charset=utf-8\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n",
        encoding="utf-8",
    )
    (out / "netlify.toml").write_text('[build]\n  publish = "."\n', encoding="utf-8")
    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint Pascal Editor] Packaged static WebGPU+WASM bundle -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
