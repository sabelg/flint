---
name: flint-studio-director
description: Lead router and quality-gate orchestrator for all local Flint Engine v5 creative, 3D, physics, vision, audio, and WebGPU workflows. Use whenever the user asks to generate, assemble, verify, or ship a multi-disciplinary 3D asset, environment, simulation, or browser showcase locally at $0 cloud credit cost on MAX 26.8 GPU.
---

# Flint Studio Director (Lead Router & Quality Gate)

Route every creative or engineering request to the right local Pure-Mojo 1.3 + MAX 26.8 GPU specialist skill and enforce Flint's zero-warning, visual-verification quality gate.

## 1. Core Local Loop (Zero Cloud Credits)
1. **Discover & Route:** Pick the matching specialist skill below—never guess APIs or fall back to external C++/Python/Three.js wrappers.
2. **Compute & Footprint Budget Check:** Confirm local hardware (`bash tools/flint.sh doctor`), native `--Werror` flags (`-O3 --fp-mode contract=off --Werror`), and target WASM size (`< 100 KiB` total static web bundle).
3. **Execute & Benchmark:** Run native MAX 26.8 GPU tests on GB10 and/or compile freestanding `wasm32-unknown-unknown` SIMD128 via `tools/sketch_wasm.py`.
4. **Quality Gate & Refine Loop:**
   - Native Mojo: `0` warnings under `--Werror`, bit-tight CPU/GPU parity, `python3 tools/flint_cli.py --check-orphans` PASS.
   - WebGPU/WASM: `node --check`, `getCompilationInfo()` + `uncapturederror` clean, `0` console errors, `0` failed HTTP requests, visual inspection of host-verified screenshots.

## 2. Specialist Routing Table

| Domain | Skill | Primary Engine Modules |
|---|---|---|
| 3D Parametric / Modular Assets | `flint-3d-modeling` | `procedural.{sdf,subd,arch_kit,part_mating,mesh_quality}` |
| Characters From Tables | `flint-figure` | `procedural.figure_recipe`, `render.figure_review`, `flint figure` |
| Product Reels & Exploded Views | `flint-3d-reel` | `render_reel`, `exploded_view`, `flint video` |
| Photo/Video Inverse Rendering | `flint-unrender` | `Stage3D`, `unrender_fit`, `qa_score` |
| Mechanical CAD & 2D Explainers | `flint-visualize` | `procedural.{brep,dxf}`, `flint visualize/cad/dxf` |
| Scan-to-BIM & Architectural Editor | `flint-scan-to-bim` | `bim.{scan_to_bim,authority}`, `examples/flint_pascal_editor` |
| 360° Panoramas, Skyboxes & IBL | `flint-360-skyboxes` | `ml.iris360_gpu`, `ml.flux2_t2i`, `examples/flint_iris360` |
| PBR Microstructure & Patina | `flint-textures-pbr` | `procedural.{pbr_atlas,micro_materials_gpu}`, `flint pbr/studies` |
| Physically Stable 3D Scenes & MHR | `flint-scene-stability` | `physics.rest3d_gpu`, `ml.sam3d_gpu`, `examples/flint_{rest3d,sam3d}` |
| Photogrammetry, SfM & DEM/Ortho | `flint-photogrammetry` | `vision.sfm_gpu`, `examples/flint_websfm` |
| Cloth Cutting, Layers & Ocean SWE | `flint-cloth-water-sim` | `physics.{cloth_gpu,xpbd_tear,watery_gpu}`, `examples/flint_{threadfit,watery}` |
| Procedural Audio, TTS & Music | `flint-audio-music` | `audio`, `cycles`, `ml.{kokoro,magenta_rt}` |
| Dual Human + RL Games | `flint-game-anything` | `ai.agent_env`, `flint game` |
| Scroll-Driven 3D Walk-In Sites | `flint-walk-in` | `examples/flint_walkin` |
| Pure-Mojo WASM + WebGPU Shipping | `flint-webgpu-deploy` | `tools/sketch_wasm.py`, strict WGSL & Netlify deploy |
