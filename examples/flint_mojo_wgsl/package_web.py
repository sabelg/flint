#!/usr/bin/env python3
"""Package Flint MojoGPU -> WGSL Live Compiler Studio for Netlify deployment."""

import argparse
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Flint MojoGPU -> WGSL Studio")
    parser.add_argument("--out", default=str(SRC / "dist"))
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for fname in ("index.html", "app.js", "flint_mojo_wgsl.wasm"):
        shutil.copy2(SRC / fname, out / fname)
    (out / "netlify.toml").write_text('[build]\n  publish = "."\n', encoding="utf-8")
    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint MojoGPU->WGSL] Packaged static WebGPU studio -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
