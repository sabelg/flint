#!/usr/bin/env python3
"""Compile `flint_fflate_wasm.mojo` -> `flint_fflate.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import sketch_wasm  # noqa: E402

EXPORTS = (
    "ff_state_size",
    "ff_in_ptr",
    "ff_out_ptr",
    "ff_dec_ptr",
    "ff_zip_ptr",
    "ff_name_ptr",
    "ff_hist_ptr",
    "ff_match_map_ptr",
    "ff_run_compress",
    "ff_inflate_raw",
    "ff_zip_reset",
    "ff_zip_add_inbuf",
    "ff_zip_finish",
    "ff_get_crc32",
    "ff_get_adler32",
    "ff_get_entropy",
    "ff_get_lz_matches",
    "ff_get_lz_matched_bytes",
    "ff_get_lz_literals",
    "ff_get_roundtrip_diffs",
)


def find_mojo() -> str:
    for cand in (
        ROOT / ".pixi/envs/default/bin/mojo",
        Path("/home/user/flint/.pixi/envs/default/bin/mojo"),
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("mojo")
    if found:
        return found
    raise FileNotFoundError("Could not locate `mojo` compiler binary")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Flint Fflate Pure-Mojo WASM32 binary")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_fflate.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_fflate_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=True, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-fflate-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_fflate_wasm", EXPORTS)
        math_syms = sketch_wasm.MATH_IMPORTS + sketch_wasm.AUDIO_EXTRA_MATH_IMPORTS
        allowed = math_syms + [name + "f" for name in math_syms]
        imports_file = work / "imports"
        imports_file.write_text("\n".join(allowed) + "\n", encoding="utf-8")
        link = [
            *linker_cmd, "--no-entry", "--gc-sections", "--export-memory", "--export=__heap_base",
            "-z", "stack-size=65536", *(f"--export={e}" for e in EXPORTS),
            "--fatal-warnings", "--strip-debug", "--compress-relocations",
            f"--allow-undefined-file={imports_file}", str(obj), "-o", str(dest),
        ]
        subprocess.run(link, check=True)
    print(f"[Flint Fflate WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
