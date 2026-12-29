---
name: flint-cloth-water-sim
description: Build real-time tearable/cuttable cloth, ordered multi-layer garments with 1-ring active-mask local sleep, and 256x256 Shallow-Water Equation ocean & fluid simulations on MAX 26.8 GPU and Pure-Mojo WASM + WebGPU. Use for fabric physics, garment simulation, ocean waves, glaciers, or fluid dynamics.
---

# Flint Cloth & Water Physics Simulation (`flint-cloth-water-sim`)

Run bit-exact GPU cloth and ocean simulations in 100% Pure-Mojo 1.3 with interactive WebGPU browser counterparts.

## Workflow
1. **ThreadFit GPU Cloth & Ordered Multi-Layer Garments (`src/flint/physics/cloth_gpu.mojo` & `examples/flint_threadfit/`):**
   - 9 calibrated fabric presets (*Gauze, Silk, Cotton, Hemp, Denim, Winter Wear, Sheet, Light/Heavy Quilt*).
   - 1-ring Active-Mask Local Sleep Reuse on MAX 26.8 GPU: bit-exact `0.0 m` parity vs dense solver while skipping `~79.5%` vertex-passes.
   - Ordered Multi-Layer Contact (*Inner Skirt → Outer Coat → Sash*) eliminating inter-layer clipping (`0` remaining clips).
   - Verify: `pixi run mojo -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_cloth_gpu.mojo`.
2. **Watery GPU Ocean & SWE Fluid (`src/flint/physics/watery_gpu.mojo` & `examples/flint_watery/`):**
   - `256×256` Shallow-Water Equation solver on MAX 26.8 GPU (`0.0025 ms/step`, `max|CPU-GPU| = 9.54e-7`).
   - Browser WebGPU 6-scene ocean/glacier/whirlpool/Snell's-window showcase (`12.6 KiB` WASM).

## Quality Gate
- Local-sleep reuse matches dense solver to `< 1e-5 m` (`0.0 m` with full 1-ring wake).
- Zero NaN explosions under freehand blade slicing or sudden braking inertia.
