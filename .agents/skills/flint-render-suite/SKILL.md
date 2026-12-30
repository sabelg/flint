---
name: flint-render-suite
description: Physics-based, spectral, differentiable, polarized, VFX, SciVis, and Hybrid RT rendering plus Pure-Mojo-to-WGSL/SPIR-V shader compilation (`flint luxcore`, `flint mitsuba`, `flint appleseed`, `flint ospray`, `flint threert`, `flint wgsl`; Studio MCP v2 `render.luxcore_transport`, `render.mitsuba_diff`, `render.appleseed_vfx`, `render.ospray_scivis`, `render.threert_benchmark`, `shader.compile_mojo_wgsl`).
---

# Flint Physics-Based, Differentiable & Hybrid RT Render Suite (`flint-render-suite`)

Use this skill whenever a task requires spectral/caustic light transport, differentiable inverse rendering, polarized optics, VFX light-trees/subsurface scattering, SIMD-8 SciVis volume/isosurface rendering, hybrid Vulkan RT benchmarking, or compiling Pure-Mojo kernels to WebGPU WGSL / SPIR-V 1.5.

## Engine Subsystems, CLI & Studio MCP v2

| Capability | CLI Command | Studio MCP v2 Tool | Pure-Mojo Module |
|---|---|---|---|
| **Spectral, Thin-Film, PSSMLT, BIDIRVM & Volumes** (`LuxCore` parity) | `flint luxcore <spectral\|bidir\|volumes\|pipeline\|all>` | `render.luxcore_transport` | [luxcore_transport.mojo](file:///home/user/flint-unified/src/flint/render/luxcore_transport.mojo) |
| **O(1) PRB Differentiable, Projective Edges, LargeSteps & Stokes/Mueller Polarized** (`Mitsuba 3` parity) | `flint mitsuba <prb\|projective\|largesteps\|polarized\|spectral\|all>` | `render.mitsuba_diff` | [mitsuba_diff.mojo](file:///home/user/flint-unified/src/flint/render/mitsuba_diff.mojo) |
| **512-Light LightTree, Kulla-Conty GGX, Chiang Hair, BSSRDF, Cryptomatte & Double-Gauss Lens** (`Appleseed` parity) | `flint appleseed <lighttree\|ggx\|bssrdf\|adaptive\|lens\|all>` | `render.appleseed_vfx` | [appleseed_vfx.mojo](file:///home/user/flint-unified/src/flint/render/appleseed_vfx.mojo) |
| **Native SIMD-8 Ray Packets, Macrocell Volumes, Isosurfaces, SphericalQuad & Sort-Last MPI** (`OSPRay` parity) | `flint ospray <simd8\|isosurface\|squad\|sortlast\|all>` | `render.ospray_scivis` | [ospray_scivis.mojo](file:///home/user/flint-unified/src/flint/render/ospray_scivis.mojo) |
| **Flat Scene-Packet Bridge, CIE D65 CIELAB dE76 & Hybrid RT vs Raster** (`ThreeRT` parity) | `flint threert [scene\|all] [--merged] [--verify-vulkan]` | `render.threert_benchmark` | [threert_hybrid_bridge.mojo](file:///home/user/flint-unified/src/flint/render/threert_hybrid_bridge.mojo) |
| **Pure-Mojo 1.3 -> WebGPU WGSL & SPIR-V 1.5 Compiler** | `flint wgsl [preset\|--opt N\|--check-spirv\|--verify-vulkan]` | `shader.compile_mojo_wgsl` | [mojo_to_wgsl.mojo](file:///home/user/flint-unified/src/flint/render/mojo_to_wgsl.mojo) |

## Verification Gate
- Compile & verify strictly with `-I src -I tests -O3 --fp-mode contract=off --Werror` (zero warnings, zero NaNs).
- Export headless `.ppm` renders with `--dir <OUT_DIR>` for visual/metric checks (`CIELAB dE76`, Fresnel/Brewster/Malus identities, energy conservation).
