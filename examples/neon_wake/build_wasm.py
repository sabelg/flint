#!/usr/bin/env python3
"""Compile `examples/neon_wake/neon_wake_wasm.mojo` -> `examples/neon_wake/neon_wake.wasm`
using Flint Engine v5's freestanding Pure-Mojo WASM32 compiler (`tools/sketch_wasm.py`).

Usage:
    python3 examples/neon_wake/build_wasm.py [--simd128]
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import sketch_wasm  # noqa: E402

NEON_WAKE_EXPORTS = (
    "flint_nw_state_size",
    "flint_nw_init",
    "flint_nw_build_mesh",
    "flint_nw_static_idx_count",
    "flint_nw_static_pos_ptr",
    "flint_nw_static_norm_ptr",
    "flint_nw_static_uv_ptr",
    "flint_nw_static_idx_ptr",
    "flint_nw_step",
    "flint_nw_set_mode",
    "flint_nw_respawn_local",
    "flint_nw_set_remote_pilot",
    "flint_nw_ribbon_pos_ptr",
    "flint_nw_ribbon_norm_ptr",
    "flint_nw_ribbon_uv_ptr",
    "flint_nw_ribbon_col_ptr",
    "flint_nw_ribbon_idx_ptr",
    "flint_nw_ribbon_active_ptr",
    "flint_nw_jet_mats_ptr",
    "flint_nw_thrust_mats_ptr",
    "flint_nw_shock_mats_ptr",
    "flint_nw_shock_info_ptr",
    "flint_nw_shock_count",
    "flint_nw_lights_ptr",
    "flint_nw_camera_ptr",
    "flint_nw_pilot_hud_ptr",
    "flint_nw_radar_buildings_ptr",
    "flint_nw_radar_trails_ptr",
    "flint_nw_radar_trail_counts_ptr",
    "flint_nw_kill_feed_ptr",
    "flint_nw_kill_feed_count",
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
    parser = argparse.ArgumentParser(description="Build Pure-Mojo Neon Wake WASM32 binary")
    parser.add_argument("--simd128", action="store_true", help="Enable WebAssembly SIMD128")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "neon_wake.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "neon_wake_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=args.simd128, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-neon-wake-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "neon_wake_wasm", NEON_WAKE_EXPORTS)
        math_syms = sketch_wasm.MATH_IMPORTS + sketch_wasm.AUDIO_EXTRA_MATH_IMPORTS
        allowed = math_syms + [name + "f" for name in math_syms]
        imports_file = work / "imports"
        imports_file.write_text("\n".join(allowed) + "\n", encoding="utf-8")

        link_args = [
            *linker_cmd,
            "--no-entry",
            "--gc-sections",
            "--export-memory",
            "--export=__heap_base",
            "-z", "stack-size=65536",
            *[f"--export={sym}" for sym in NEON_WAKE_EXPORTS],
            "--fatal-warnings",
            "--strip-debug",
            "--compress-relocations",
            f"--allow-undefined-file={imports_file}",
            str(obj),
            "-o",
            str(dest),
        ]
        subprocess.run(link_args, check=True)

    size_kb = dest.stat().st_size / 1024.0
    print(f"[Flint Mojo->WASM] Built {dest} ({size_kb:.1f} KiB, {len(NEON_WAKE_EXPORTS)} exports, -O3 --Werror)")


if __name__ == "__main__":
    main()
