---
name: flint-360-skyboxes
description: Generate seamless 360-degree equirectangular panoramas, 6-face cubemaps, and live PBR IBL skyboxes locally in Pure-Mojo 1.3 + MAX 26.8 GPU. Use whenever the user asks for skyboxes, 360 panoramas, HDRI lighting environments, spherical photo projection, or cubemap unfolding.
---

# Flint 360° Skyboxes & Spherical IBL (`flint-360-skyboxes`)

Generate mathematically seamless `2:1` equirectangular 360° worlds, project 1–4 perspective reference photos onto the sphere, and unfold into 6-face cubemaps & PBR IBL probes.

## Workflow
1. **6-Direction Structured Prompt:** Use `compose_iris360_prompt(place, ahead, right, behind, left, overhead, underfoot, no_people=True)` from `src/flint/ml/iris360_gpu.mojo` to specify all 6 viewing directions cleanly.
2. **Native MAX 26.8 GPU Kernels (`src/flint/ml/iris360_gpu.mojo`):**
   - `run_iris360_int8_linear_gpu`: Per-channel Int8 quantized linear layers (`4.0×` vs F32, `rel_L2 ~ 0.00025`).
   - `run_iris360_spherical_pipeline_gpu`: Multi-photo perspective→equirectangular spherical projection + circular `±180°` wrap-around padding (`seam_err == 0.0`) + 6-face cubemap baking.
   - Verify with `pixi run mojo -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_iris360_gpu.mojo`.
3. **Browser 360° Viewer & IBL Studio (`examples/flint_iris360/`):**
   - Build WASM (`12.9 KiB`): `python3 examples/flint_iris360/build_wasm.py`.
   - Verify `360° Look`, `Little Planet`, `IBL Orbs` (Gold/Chrome/Glass), `Equirectangular 2:1` with 180° seam shift, and `6-Face Cubemap`.

## Quality Gate
- Circular `±180°` wrap-around seam error strictly `0.0` on GPU (`< 0.04` RMSE on procedural WASM).
- Live IBL reflection orbs clearly mirror the horizon, sky, and underfoot detail without pinching at poles.
