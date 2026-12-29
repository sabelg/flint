---
name: flint-photogrammetry
description: Run Structure-from-Motion (SfM), multi-view stereo (MVS), damped Levenberg-Marquardt bundle adjustment, DEM hillshade, true orthophoto generation, and Scan-to-BIM ingestion in Pure-Mojo 1.3 + MAX 26.8 GPU. Use for drone photos, multi-view 3D reconstruction, point clouds, or aerial mapping.
---

# Flint Photogrammetry & WebSfM (`flint-photogrammetry`)

Reconstruct metric 3D point clouds, camera trajectories, Digital Elevation Models (DEM), and True Orthophotos directly from multi-view photos—either on MAX 26.8 GPU or 100% client-side in WebGPU + WASM.

## Workflow
1. **Native MAX 26.8 GPU SfM (`src/flint/vision/sfm_gpu.mojo`):**
   - GPU 64-D L2 descriptor matcher + Lowe's ratio test.
   - GPU exact 2-ray algebraic triangulation (`max_3D_err ~ 1e-5 m`).
   - GPU PatchMatch MVS depth sweep + damped Levenberg-Marquardt Bundle Adjustment (`RMSE -> < 0.05 px`).
   - Bridge directly into `flint.bim.scan_to_bim` (`BimSceneAuthority`).
   - Verify: `pixi run mojo -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_sfm_gpu.mojo`.
2. **Browser Client-Side Photogrammetry (`examples/flint_websfm/`):**
   - Compile `18.2 KiB` Pure-Mojo WASM (`python3 examples/flint_websfm/build_wasm.py`): supports local uploaded photos OR built-in drone/courtyard datasets, 4 pipeline stages, `Matches` pair & camera graph, `128×128` DEM + Orthophoto, and PLY/OBJ/GLB export.

## Quality Gate
- BA reprojection RMSE strictly decreases after LM iterations.
- Zero photos uploaded to any external server in browser mode.
