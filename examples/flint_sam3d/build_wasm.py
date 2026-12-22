#!/usr/bin/env python3
"""Compile `flint_sam3d_wasm.mojo` -> `flint_sam3d.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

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
    "sam_state_size",
    "sam_init",
    "sam_set_frame",
    "sam_set_bbox",
    "sam_set_ema",
    "sam_set_depth_scale",
    "sam_paint_mask",
    "sam_clear_mask",
    "sam_reconstruct_object",
    "sam_photo_ptr",
    "sam_mask_ptr",
    "sam_verts_ptr",
    "sam_indices_ptr",
    "sam_lines_ptr",
    "sam_joints_2d_ptr",
    "sam_get_vert_count",
    "sam_get_idx_count",
    "sam_get_line_count",
    "sam_get_mask_pixels",
    "sam_get_iou",
    "sam_get_confidence",
    "sam_get_cam_dist",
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
    parser = argparse.ArgumentParser(description="Build Flint SAM-3D Pure-Mojo WASM32 binary")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_sam3d.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_sam3d_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=True, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-sam3d-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_sam3d_wasm", EXPORTS)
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
    print(f"[Flint SAM-3D WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
