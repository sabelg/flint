#!/usr/bin/env python3
"""Compile `examples/flint_bim/flint_bim_wasm.mojo` -> `examples/flint_bim/flint_bim.wasm`
using Flint Engine v5's freestanding Pure-Mojo WASM32 compiler (`tools/sketch_wasm.py`).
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

BIM_EXPORTS = (
    "flint_bim_state_size",
    "flint_bim_init",
    "flint_bim_clear",
    "flint_bim_load_showcase",
    "flint_bim_push_elem",
    "flint_bim_elem_count",
    "flint_bim_meta_ptr",
    "flint_bim_data_ptr",
    "flint_bim_build_mesh",
    "flint_bim_mesh_idx_count",
    "flint_bim_mesh_pos_ptr",
    "flint_bim_mesh_norm_ptr",
    "flint_bim_mesh_uv_ptr",
    "flint_bim_mesh_idx_ptr",
    "flint_bim_gen_texture",
    "flint_bim_tex_ptr",
    "flint_bim_run_clashes",
    "flint_bim_clash_ptr",
    "flint_bim_pick",
    "flint_bim_pick_ptr",
    "flint_bim_step",
    "flint_bim_fly_to",
    "flint_bim_camera_ptr",
    "flint_bim_carbon_ptr",
    "flint_bim_set_carbon_scenario",
    "flint_bim_propose_fix",
    "flint_bim_fix_ptr",
    "flint_bim_apply_move",
    "flint_bim_set_fire",
    "flint_bim_solar_dir",
    "flint_bim_solar_ptr",
    "flint_bim_gen_scan_splats",
    "flint_bim_splat_ptr",
    "flint_bim_spine_ptr",
    "flint_bim_rte_ptr",
    "flint_bim_build_swept_pipe",
    "flint_bim_build_wall_void",
    "flint_bim_rte_split",
    "flint_bim_sim_state_size",
    "flint_bim_sim_init",
    "flint_bim_solve_fea",
    "flint_bim_fea_util_ptr",
    "flint_bim_fea_dispy_ptr",
    "flint_bim_fea_dispx_ptr",
    "flint_bim_fea_summary_ptr",
    "flint_bim_solve_acoustics",
    "flint_bim_acoust_rays_ptr",
    "flint_bim_acoust_summary_ptr",
    "flint_bim_init_egress",
    "flint_bim_step_egress",
    "flint_bim_egress_agents_ptr",
    "flint_bim_egress_summary_ptr",
    "flint_bim_solve_thermal_lca",
    "flint_bim_thermal_flux_ptr",
    "flint_bim_lca_summary_ptr",
    "flint_bim_snap_out_ptr",
    "flint_bim_author_set_bounds",
    "flint_bim_author_delete",
    "flint_bim_author_shift_level",
    "flint_bim_author_shift_grid",
    "flint_bim_author_snap_wall",
    "flint_bim_pro_state_size",
    "flint_bim_pro_init",
    "flint_bim_pro_in_ptr",
    "flint_bim_pro_wall_out_ptr",
    "flint_bim_pro_stair_out_ptr",
    "flint_bim_pro_topo_out_ptr",
    "flint_bim_pro_mep_out_ptr",
    "flint_bim_pro_elec_out_ptr",
    "flint_bim_pro_rebar_out_ptr",
    "flint_bim_pro_eval_wall",
    "flint_bim_pro_build_roof",
    "flint_bim_pro_build_stair",
    "flint_bim_pro_solve_topo",
    "flint_bim_pro_solve_mep",
    "flint_bim_pro_solve_elec",
    "flint_bim_pro_solve_rebar",
    "flint_bim_v100_state_size",
    "flint_bim_v100_init",
    "flint_bim_v100_out_ptr",
    "flint_bim_v100_topo_ptr",
    "flint_bim_v100_energy_ptr",
    "flint_bim_v100_microgrid_ptr",
    "flint_bim_v100_mchist_ptr",
    "flint_bim_v100_solve_civil",
    "flint_bim_v100_build_bridge",
    "flint_bim_v100_solve_wind_seismic",
    "flint_bim_v100_solve_energy_8760",
    "flint_bim_v100_solve_simp",
    "flint_bim_v100_solve_mc",
    "flint_bim_v100_solve_microgrid",
    "flint_bim_v100_bench_octree",
    "flint_bim_v100_solve_extreme_dc",
    "flint_bim_v100_solve_qubo",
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
    parser = argparse.ArgumentParser(description="Build Pure-Mojo Flint BIM Studio WASM32 binary")
    parser.add_argument("--simd128", action="store_true", help="Enable WebAssembly SIMD128")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "flint_bim.wasm"))
    args = parser.parse_args()

    mojo = find_mojo()
    source = Path(__file__).resolve().parent / "flint_bim_wasm.mojo"
    dest = Path(args.out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    backend = sketch_wasm.create_wasm_backend(mojo=mojo, simd128=args.simd128, atomics=False)
    linker_cmd = sketch_wasm.resolve_wasm_linker(mojo)

    with tempfile.TemporaryDirectory(prefix="flint-bim-wasm-") as tmp:
        work = Path(tmp)
        obj = sketch_wasm._runtime_object(mojo, backend, work, source, "flint_bim_wasm", BIM_EXPORTS)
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
            *[f"--export={sym}" for sym in BIM_EXPORTS],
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
    print(f"[Flint BIM Mojo->WASM] Built {dest} ({size_kb:.1f} KiB, {len(BIM_EXPORTS)} exports, -O3 --Werror)")


if __name__ == "__main__":
    main()
