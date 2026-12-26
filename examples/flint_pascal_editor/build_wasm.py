#!/usr/bin/env python3
"""Compile `flint_pascal_wasm.mojo` -> `flint_pascal.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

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
    "fp_state_size",
    "fp_init",
    "fp_nodes_ptr",
    "fp_pos_ptr",
    "fp_norm_ptr",
    "fp_rgba_ptr",
    "fp_mat_ptr",
    "fp_idx_ptr",
    "fp_edge_ptr",
    "fp_scan_xyz_ptr",
    "fp_scan_rgba_ptr",
    "fp_diags_ptr",
    "fp_out_nodes_ptr",
    "fp_set_counts",
    "fp_vert_count",
    "fp_idx_count",
    "fp_edge_vert_count",
    "fp_scan_pt_count",
    "fp_diag_count",
    "fp_out_node_count",
    "fp_ransac_rmse_mm",
    "fp_validate",
    "fp_rebuild_mesh",
    "fp_generate_demo_scan",
    "fp_run_ransac_scan_to_bim",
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
    parser = argparse.ArgumentParser(description="Build Flint Pascal Scan-to-BIM Mojo WASM32 binary")
    parser.add_argument("--simd128", action="store_true", default=True)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_pascal.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_pascal_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=args.simd128, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-pascal-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_pascal_wasm", EXPORTS)
        math_syms = sketch_wasm.MATH_IMPORTS + sketch_wasm.AUDIO_EXTRA_MATH_IMPORTS
        allowed = math_syms + [name + "f" for name in math_syms]
        imports_file = work / "imports"
        imports_file.write_text("\n".join(allowed) + "\n", encoding="utf-8")
        link = [
            *linker_cmd,
            "--no-entry",
            "--gc-sections",
            "--export-memory",
            "--export=__heap_base",
            "-z", "stack-size=65536",
            *(f"--export={e}" for e in EXPORTS),
            "--fatal-warnings",
            "--strip-debug",
            "--compress-relocations",
            f"--allow-undefined-file={imports_file}",
            str(obj),
            "-o",
            str(dest),
        ]
        subprocess.run(link, check=True)
    print(f"[Flint Pascal WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
