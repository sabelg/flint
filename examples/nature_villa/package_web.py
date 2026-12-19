#!/usr/bin/env python3
"""Package the Flint WebGPU tour as a static folder and optionally one offline file."""

import argparse
import base64
import re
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
    parser.add_argument("--standalone", type=Path, help="Also create a portable HTML file with embedded scripts and WASM")
    args = parser.parse_args()

    out = Path(args.out).resolve()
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

    if args.standalone:
        destination = args.standalone.resolve()
        if destination in (SRC_DIR / "index.html", out / "index.html"):
            parser.error("Use a separate filename for the standalone HTML")
        html = (out / "index.html").read_text(encoding="utf-8")
        for name in WEBGPU_SCRIPTS:
            source = (out / "tools" / name).read_text(encoding="utf-8")
            source = re.sub(r"</script", lambda m: r"<\/" + m[0][2:], source, flags=re.I)
            tag = r'<script src="\./tools/' + re.escape(name) + r'(?:\?[^"]*)?"></script>'
            html, count = re.subn(tag, lambda _: "<script>" + source + "</script>", html)
            if count != 1:
                raise ValueError(f"Expected one script reference for {name}, found {count}")
        wasm = base64.b64encode((out / "nature_villa.wasm").read_bytes()).decode("ascii")
        html, count = re.subn(r'"\./nature_villa\.wasm(?:\?[^"]*)?"', f'"data:application/wasm;base64,{wasm}"', html)
        if count != 1:
            raise ValueError(f"Expected one WASM reference, found {count}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(html, encoding="utf-8")
        print(f"[Flint Nature Villa 13] Standalone tour -> {destination} ({destination.stat().st_size / 1024:.1f} KiB)")

    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint Nature Villa 13] Packaged self-contained WebGPU+WASM site -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
