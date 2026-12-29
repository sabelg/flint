#!/usr/bin/env python3
"""Package Flint Skills & WebGPU Showcase Hub static site for Netlify deployment."""

import argparse
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Flint Skills Hub static site")
    parser.add_argument("--out", default=str(SRC / "dist"))
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for fname in ("index.html", "app.js"):
        shutil.copy2(SRC / fname, out / fname)

    (out / "_headers").write_text(
        "/*.js\n  Content-Type: application/javascript; charset=utf-8\n  Cache-Control: public, max-age=0, must-revalidate\n",
        encoding="utf-8",
    )
    (out / "netlify.toml").write_text('[build]\n  publish = "."\n', encoding="utf-8")
    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint Skills Hub] Packaged static bundle -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
