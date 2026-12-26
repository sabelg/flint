#!/usr/bin/env python3
"""Compile `flint_meshopt_wasm.mojo` -> `flint_meshopt.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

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
    "mopt_state_size",
    "mopt_init",
    "mopt_set_preset",
    "mopt_set_pipeline",
    "mopt_set_vcam",
    "mopt_base_pos_ptr",
    "mopt_base_idx_ptr",
    "mopt_commit_custom_mesh",
    "mopt_gpu_verts_ptr",
    "mopt_gpu_vert_count",
    "mopt_glines_ptr",
    "mopt_gline_count",
    "mopt_work_pos_ptr",
    "mopt_work_nrm_ptr",
    "mopt_work_idx_ptr",
    "mopt_get_vcount",
    "mopt_get_tcount",
    "mopt_get_ml_count",
    "mopt_get_culled_ml",
    "mopt_get_culled_tris",
    "mopt_get_raw_acmr",
    "mopt_get_cur_acmr",
    "mopt_get_raw_atvr",
    "mopt_get_cur_atvr",
    "mopt_get_raw_overfetch",
    "mopt_get_cur_overfetch",
    "mopt_get_cur_overdraw",
    "mopt_get_raw_bytes",
    "mopt_get_quant_bytes",
    "mopt_get_codec_bytes",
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
    parser = argparse.ArgumentParser(description="Build Flint MeshOpt Pure-Mojo WASM32 binary")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_meshopt.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_meshopt_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=True, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-meshopt-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_meshopt_wasm", EXPORTS)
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
    print(f"[Flint MeshOpt WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
