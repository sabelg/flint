#!/usr/bin/env python3
"""Compile `flint_forma123_wasm.mojo` -> `flint_forma123.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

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
    "cad_state_size",
    "cad_init",
    "cad_set_params",
    "cad_verts_ptr",
    "cad_edges_ptr",
    "cad_sec_segs_ptr",
    "cad_aabbs_ptr",
    "cad_contact_dist_ptr",
    "cad_contact_state_ptr",
    "cad_get_vert_count",
    "cad_get_tri_count",
    "cad_get_edge_vert_count",
    "cad_get_sec_seg_count",
    "cad_get_part_count",
    "cad_get_watertight",
    "cad_get_genus",
    "cad_get_volume_cm3",
    "cad_get_area_cm2",
    "cad_get_sec_area_cm2",
    "cad_get_y_cut",
    "cad_get_bbox_dim",
    "cad_solve_sketch_2d",
    "cad_sketch_pts_ptr",
    "cad_get_sketch_dof",
    "cad_get_sketch_iters",
    "cad_op_buf_ptr",
    "cad_exec_program",
    "cad_extrude_sketch_2d",
    "cad_set_feature_opts",
    "cad_set_feature_state",
    "cad_drag_sketch_pt",
    "cad_step_tri_buf_ptr",
    "cad_load_step_tris",
    "cad_load_step_tris_scaled",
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
    parser = argparse.ArgumentParser(description="Build Flint Forma123 Pure-Mojo WASM32 binary")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_forma123.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_forma123_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=True, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-forma123-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_forma123_wasm", EXPORTS)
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
    print(f"[Flint Forma123 WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
