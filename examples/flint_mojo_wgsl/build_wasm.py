#!/usr/bin/env python3
"""Compile Flint's Mojo to WGSL compiler -> `flint_mojo_wgsl.wasm` (Pure-Mojo WASM32 SIMD128, no host imports)."""

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sketch_wasm  # noqa: E402

EXPORTS = ("flint_wgsl_compile", "flint_wgsl_spirv")


def find_mojo() -> str:
    pinned = ROOT / ".pixi/envs/default/bin/mojo"
    found = str(pinned) if pinned.is_file() else shutil.which("mojo")
    if not found:
        raise FileNotFoundError("Could not locate `mojo` compiler binary")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Mojo to WGSL compiler for the browser")
    parser.add_argument("--out", type=Path, default=HERE / "flint_mojo_wgsl.wasm")
    args = parser.parse_args()
    dest = sketch_wasm.compile_library(find_mojo(), HERE / "flint_mojo_wgsl_wasm.mojo", args.out, EXPORTS)
    print(f"[Flint MojoGPU->WGSL] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
