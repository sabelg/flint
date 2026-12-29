#!/usr/bin/env python3
"""Compile `flint_threadfit_wasm.mojo` -> `flint_threadfit.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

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
    "tf_state_size",
    "tf_init",
    "tf_set_fabric",
    "tf_set_wind",
    "tf_set_substeps",
    "tf_set_paused",
    "tf_set_time_scale",
    "tf_set_layers",
    "tf_set_run_input",
    "tf_cut_segment",
    "tf_start_demo_cut",
    "tf_grab_begin",
    "tf_grab_move",
    "tf_grab_end",
    "tf_step",
    "tf_gpu_verts_ptr",
    "tf_gpu_indices_ptr",
    "tf_gpu_cut_lines_ptr",
    "tf_gpu_wire_lines_ptr",
    "tf_gpu_capsules_ptr",
    "tf_get_vert_count",
    "tf_get_index_count",
    "tf_get_cut_edge_count",
    "tf_get_cut_seg_count",
    "tf_get_wire_seg_count",
    "tf_get_capsule_count",
    "tf_get_sleep_percent",
    "tf_get_clips_resolved",
    "tf_get_clips_remaining",
    "tf_get_runner_speed",
    "tf_get_demo_active",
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
    parser = argparse.ArgumentParser(description="Build Flint ThreadFit Pure-Mojo WASM32 binary")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_threadfit.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_threadfit_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=True, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-threadfit-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_threadfit_wasm", EXPORTS)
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
    print(f"[Flint ThreadFit WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
