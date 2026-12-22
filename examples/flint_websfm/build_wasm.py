#!/usr/bin/env python3
"""Compile `flint_websfm_wasm.mojo` -> `flint_websfm.wasm` (Pure-Mojo freestanding WASM32 SIMD128)."""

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
    "sfm_state_size",
    "sfm_init_dataset",
    "sfm_setup_user_views",
    "sfm_extract_all_features",
    "sfm_match_and_verify",
    "sfm_triangulate_and_ba",
    "sfm_dense_and_dem",
    "sfm_georef_sim3",
    "sfm_images_ptr",
    "sfm_cams_ptr",
    "sfm_kp_counts_ptr",
    "sfm_kp_uv_ptr",
    "sfm_matches_ptr",
    "sfm_pairs_ptr",
    "sfm_sparse_xyz_ptr",
    "sfm_sparse_rgb_ptr",
    "sfm_dense_xyz_ptr",
    "sfm_dense_rgba_ptr",
    "sfm_dem_rgba_ptr",
    "sfm_ortho_rgba_ptr",
    "sfm_get_view_count",
    "sfm_get_kp_total",
    "sfm_get_match_total",
    "sfm_get_sparse_count",
    "sfm_get_dense_count",
    "sfm_get_ba_init_rmse",
    "sfm_get_ba_final_rmse",
    "sfm_get_dem_min",
    "sfm_get_dem_max",
    "sfm_dem_h_ptr",
    "sfm_dem_cnt_ptr",
    "sfm_gcp_xyz_ptr",
    "sfm_gcp_kind_ptr",
    "sfm_get_gcp_count",
    "sfm_get_gcp_rmse_mm",
    "sfm_get_chk_rmse_mm",
    "sfm_get_sim3_scale",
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
    parser = argparse.ArgumentParser(description="Build Flint WebSfM Pure-Mojo WASM32 binary")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_websfm.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_websfm_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=True, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-websfm-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_websfm_wasm", EXPORTS)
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
    print(f"[Flint WebSfM WASM] Built {dest} ({dest.stat().st_size / 1024:.1f} KiB, {len(EXPORTS)} exports)")


if __name__ == "__main__":
    main()
