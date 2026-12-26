---
name: flint-textures-pbr
description: Synthesize exact-periodic tileable PBR texture atlases, 1024x1024 GPU microstructure materials, weathering/patina blends, and procedural shaders in Pure-Mojo 1.3 + MAX 26.8 GPU. Use for textures, materials, patina retexturing, normal/roughness/metallic baking, or GLSL/WGSL material studies.
---

# Flint PBR Textures, Microstructure & Patina (`flint-textures-pbr`)

Create zero-seam, exact-periodic PBR material sets (albedo, normal, roughness, metallic, AO, height) and 24 procedural microstructure materials at `1024×1024` on MAX 26.8 GPU.

## Workflow
1. **50-Material Exact-Periodic PBR Atlas (`flint pbr`):**
   - Search & recommend: `flint pbr list`, `flint pbr search <query>`, `flint pbr recommend <surface>`.
   - Synthesize, weather & blend patina: `flint pbr synth`, `flint pbr blend`, `flint pbr verify`.
2. **24-Material MAX 26.8 GPU Microstructure Baker (`src/flint/procedural/micro_materials_gpu.mojo`):**
   - Bakes full `1024×1024` 8-channel PBR textures in `~16.4 ms` on GB10 GPU with CPU/GPU parity `< 3.5e-5`.
   - Verify with `pixi run mojo -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_micro_materials_gpu.mojo`.
   - Also available via `flint studies <list|bake|qa|export-glsl>` and live at `examples/flint_studies_live/`.

## Quality Gate
- Exact periodic tiling verified across U and V seams (`0` visible border step).
- Avoid integer-boundary floor drift in GPU kernels by adding `+ Float32(1e-5)` inside `floor(...)` calls where exact CPU/GPU parity is asserted.
