#!/usr/bin/env python3
"""Package Flint BIM Studio (Pure-Mojo WASM + Flint WebGPU v37) into a self-contained
static bundle ready for Netlify or offline hosting.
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
    parser = argparse.ArgumentParser(description="Package Flint BIM Studio static WebGPU+WASM bundle")
    parser.add_argument("--out", default=str(SRC_DIR / "dist"))
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tools").mkdir(parents=True, exist_ok=True)

    for f in (
        "index.html",
        "bim_io.js",
        "bim_worker.js",
        "bim_ids_cad.js",
        "bim_gpu_compute.js",
        "bim_twin_collab.js",
        "bim_sheets_hlr.js",
        "bim_agent_bench.js",
        "bim_author_revit.js",
        "bim_revit_arch_dynamo.js",
        "bim_mep_draft_phase.js",
        "bim_enterprise_field.js",
        "bim_copilot_v20.js",
        "bim_v20_studio.js",
        "bim_civil_physics_v40.js",
        "bim_dfma_finance_v60.js",
        "bim_ai_city_v80.js",
        "bim_sovereign_v100.js",
        "bim_v100_hub.js",
        "bim_v5_app.js",
        "sw.js",
        "manifest.webmanifest",
        "flint_bim.wasm",
    ):
        src = SRC_DIR / f
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src}. Run `python3 examples/flint_bim/build_wasm.py --simd128` first.")
        shutil.copy2(src, out / f)

    for s in WEBGPU_SCRIPTS:
        shutil.copy2(ROOT / "tools" / s, out / "tools" / s)

    (out / "_headers").write_text(
        "/*.wasm\n"
        "  Content-Type: application/wasm\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n\n"
        "/*.js\n"
        "  Content-Type: application/javascript; charset=utf-8\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n\n"
        "/tools/*.js\n"
        "  Content-Type: application/javascript; charset=utf-8\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n\n"
        "/*.webmanifest\n"
        "  Content-Type: application/manifest+json; charset=utf-8\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n",
        encoding="utf-8",
    )
    (out / "netlify.toml").write_text('[build]\n  publish = "."\n', encoding="utf-8")

    total_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024.0
    print(f"[Flint BIM Studio] Packaged self-contained WebGPU+WASM site -> {out} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
