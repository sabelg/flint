---
name: flint-orbitscan
description: True-millimeter 3D scan metrology, 2-pass top/bottom flip ICP stitching, 4-LED photometric stereo relief recovery, Taubin + ISO M2–M8 bolt-hole CAD cleanup, ArUco 5x5 calibration mats (PDF & two-color .3mf), and 14-printer 0°/45° multi-plate .3mf packing in 100% Pure Mojo 1.3.
---

# Flint OrbitScan — True-Millimeter Scan Metrology & Print-Kit Workflow

Use this skill whenever a task involves turning raw 3D scans / photogrammetry meshes into calibrated, true-millimeter CAD geometry, stitching top/bottom flip passes, recovering micro-relief with 4-LED photometric stereo, snapping noisy scans to flat planes + ISO metric bolt holes (`M2`–`M8`), generating ArUco 5×5 calibration mats, or packing multi-part kits across 3D printer beds.

## 1. Core Pure-Mojo Engine (`src/flint/procedural/orbitscan_metrology.mojo`)

| Stage | API | Guarantee |
| :--- | :--- | :--- |
| **True-mm Calibration** | `umeyama_similarity_solve(src_pts, dst_pts, estimate_scale=True)` | Exact 3×3 Jacobi SVD with reflection guard (`det(R) = +1`), recovers `(s, R, t)` and `rmse_mm` |
| **ArUco 5×5 Mats** | `make_aruco_mat_layout(MAT_MACRO \| MAT_STANDARD \| MAT_XL_450)` + `export_aruco_mat_pdf` / `export_aruco_mat_3mf` | 1:1 true-mm Vector PDF 1.4 (`60 mm`, `110 mm`, `450 mm` 3×3 tiled) & two-color `.3mf` drop-in platter |
| **2-Pass Flip Stitch** | `orbitscan_flip_stitch(top_scan, bot_scan)` | 180° flip + 36-angle yaw + multi-seed Z-offset trimmed SVD ICP + redundant overlap pruning |
| **4-LED Relief** | `solve_photometric_stereo_4led(w, h, pixel_mm, lights, i0..i3)` | Woodham (1980) `(L^T L)^-1 L^T I` normal/albedo solver + SOR Poisson height integration (`mm`) |
| **Scan-to-CAD Cleanup** | `orbitscan_cad_cleanup(mesh)` | Taubin (`+0.50/-0.53`) smoothing + flat datum snapping + ISO 273 `M2..M8` clearance hole re-bore |
| **Print-Kit Packer** | `get_orbitscan_printer_profiles()` + `orbitscan_pack_print_kit` + `export_print_kit_3mf` | 14 curated 3D printers, automatic `0°/90°/45°` diagonal bed fit, BFDH multi-plate `.3mf` export |

## 2. Native CLI & MCP Subcommands (`33`-Command `flint-cad-v6`)

```bash
# Run full true-mm metrology + flip ICP + 4-LED relief + M3/M5 re-bore audit
./build/flint-cad-v6 orbitscan-metrology [macro|standard|xl_450]

# Run 14-printer 0°/45° bed-fit & multi-plate .3mf kit pack (default: ender3_v3)
./build/flint-cad-v6 orbitscan-printkit [bambu_a1_mini|ender3_v3|prusa_mk4s|bambu_p1s|voron_24_350|prusa_xl|...]
```

Both commands are exposed via `tools/flint_cad_mcp.py` (`SUPPORTED_NATIVE_OPS`) and verified in `tests/test_flint_orbitscan_metrology.mojo` and `tests/test_flint_v6_cli_mcp.mojo`.

## 3. Verification Gate

```bash
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_orbitscan_metrology.mojo -o build/flint-orbitscan-metrology-test && ./build/flint-orbitscan-metrology-test
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v6_cli_mcp.mojo -o build/flint-v6-cli-mcp-test && ./build/flint-v6-cli-mcp-test
python3 tools/flint_cad_mcp.py --self-test
```
