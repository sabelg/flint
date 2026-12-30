---
name: flint-studio-director
description: Lead router and quality-gate orchestrator for all 33 local Flint Engine v5/v6 creative, 3D, CAD, BIM, GIS, rendering, character, physics, vision, audio, and WebGPU skills (22 Studio MCP v2 tools, 57 native CLI ops). Use whenever the user asks to generate, assemble, verify, or ship a multi-disciplinary 3D asset, environment, simulation, or browser showcase locally at $0 cloud credit cost on MAX 26.8 GPU.
---

# Flint Studio Director (Lead Router & Quality Gate)

Route every creative or engineering request to the right local Pure-Mojo 1.3 + MAX 26.8 GPU specialist skill and enforce Flint's zero-warning, visual-verification quality gate.

## 1. Core Local Loop (Zero Cloud Credits)
1. **Discover & Route:** Pick the matching specialist skill below—never guess APIs or fall back to external C++/Python/Blender/Three.js wrappers.
2. **Compute & Footprint Budget Check:** Confirm local hardware (`bash tools/flint.sh doctor`), native `--Werror` flags (`-I src -I tests -O3 --fp-mode contract=off --Werror`), and target WASM size (`< 100 KiB` total static web bundle).
3. **Execute & Benchmark:** Run native MAX 26.8 GPU / Pure-Mojo tests and/or compile freestanding `wasm32-unknown-unknown` SIMD128 via `tools/sketch_wasm.py`.
4. **Quality Gate & Refine Loop:**
   - Native Mojo: `0` warnings under `--Werror`, `python3 tools/flint_cli.py --check-orphans` PASS, AOT `tests/test_flint_v5_whole_integration.mojo` (`22/22` Studio MCP v2 tools) PASS, `python3 tools/flint_cad_mcp.py --self-test` (`57` native ops) PASS.
   - Autonomous Visual QA: Run `flint cvqa` (`flint-cv-qa`) for 4-view + 3-view Holdout anti-overfit, hair-off `peek`, 4x defect crops, and 12-tile `.ppm` contact sheet verification.
   - WebGPU/WASM: `node --check`, `getCompilationInfo()` + `uncapturederror` clean, `0` console errors, `0` failed HTTP requests, visual inspection of host-verified screenshots.

## 2. Specialist Routing Table (All 33 Skills)

| Domain | Skill | Primary Engine Modules / CLI / MCP |
|---|---|---|
| **Physics-Based, Spectral, Diff, VFX, SciVis & Hybrid RT Rendering + WGSL** | `flint-render-suite` | `flint {luxcore,mitsuba,appleseed,ospray,threert,wgsl}`, MCP `render.*` & `shader.compile_mojo_wgsl` |
| **Unified Character Foundry, Garments, Handcraft-64, Kimodo, MeRiTA, Sotai & Anime Pilot** | `flint-character-foundry` | `flint {charstudio,merita,sotai,foundry,animepilot,joehigan,anim}`, MCP `character.*` & `anim.neko_animator` |
| **Autonomous OpenCV-Parity Visual QA & Rollback** | `flint-cv-qa` | `render.cv_visual_qa`, `flint cvqa`, MCP `render.cv_visual_qa` |
| **Quad-Mesh Vibe Modeling & Parity Shell QA** | `flint-vibe-model` | `procedural.vibe_model_qa`, `flint vibe`, MCP `mesh.vibe_qa` |
| **STEP-to-Three-View GB/T First-Angle & Quote Drafting** | `flint-step-drafting` | `procedural.step_three_view`, `flint threeview`, MCP `cad.step_three_view` |
| **Real-World GIS Terrain, SRTM/GeoTIFF DEM, SHP/OSM & Delaunay TIN** | `flint-gis-terrain` | `assets.{gis_terrain,city_gis}`, `flint gis`, MCP `assets.gis_terrain` |
| **Spatial Streaming, Metric Depth, Open3D & SDF Cutaway Metrology** | `flint-spatial-recon` | `flint {uspace,depthpro,open3d,sections}`, MCP `ml.{uspace_stream,depth_pro2}`, `mesh.open3d_geom`, `cad.sections_sdf` |
| **3D Parametric / Modular Assets** | `flint-3d-modeling` | `procedural.{sdf,subd,arch_kit,part_mating,mesh_quality}` |
| **Characters From Cross-Section Tables** | `flint-figure` | `procedural.figure_recipe`, `render.figure_review`, `flint figure` |
| **Character Groom, Hair & Wardrobe Conformance** | `flint-char-studio` | `flint char`, `.cbhair`/`.cbbind` |
| **Anime v4 Springs, Easings & Motion** | `flint-motion` | `flint motion` |
| **Product Reels & Exploded Views** | `flint-3d-reel` | `render_reel`, `exploded_view`, `flint video` |
| **Photo/Video Inverse Rendering (S0-S5)** | `flint-unrender` | `Stage3D`, `unrender_fit`, `qa_score`, `flint unrender` |
| **Mechanical CAD Cutaways & 2D Explainers** | `flint-visualize` | `procedural.{brep,dxf}`, `flint visualize/cad/dxf` |
| **Declarative `.taper` Solid Assemblies** | `flint-taper` | `procedural.taper_dsl` |
| **Evidence-Driven 2D Engineering Drafting & OQA** | `flint-saturncad` | `procedural.saturn_drafting` |
| **Scan-to-CAD Drone Harness** | `flint-scan-to-cad` | `flint scan` |
| **Scan-to-BIM, IFC4X3 & Pascal Editor** | `flint-scan-to-bim` | `bim.{scan_to_bim,graph,geom_builder,mcp_server}`, `examples/flint_pascal_editor` |
| **Architectural Studio (Zoning, IBC, HLR Axon, CSI BOM)** | `flint-arch-studio` | `procedural.arch_studio`, `studio.mcp_arch`, `flint arch/plan` |
| **Real-World Room Reconstruction (Scene Anything)** | `flint-scene-anything` | True-scale room reconstruction & provenance manifest |
| **Interactive 3D City & Immersive Maps** | `flint-immersive-map` | `assets.immersive_map`, `render.city_web_export` |
| **3D Place Authoring & Web Showcase** | `flint-place` | Interactive 3D place scenes |
| **OrbitScan Turntable Capture** | `flint-orbitscan` | Multi-angle orbit capture & reconstruction |
| **360° Panoramas, Skyboxes & IBL** | `flint-360-skyboxes` | `ml.iris360_gpu`, `ml.flux2_t2i`, `examples/flint_iris360` |
| **PBR Microstructure & Patina** | `flint-textures-pbr` | `procedural.{pbr_atlas,micro_materials_gpu}`, `flint pbr/studies` |
| **Physically Stable 3D Scenes & MHR** | `flint-scene-stability` | `physics.rest3d_gpu`, `ml.sam3d_gpu`, `examples/flint_{rest3d,sam3d}` |
| **Photogrammetry, SfM & DEM/Ortho** | `flint-photogrammetry` | `vision.sfm_gpu`, `examples/flint_websfm` |
| **Cloth Cutting, Layers & Ocean SWE** | `flint-cloth-water-sim` | `physics.{cloth_gpu,xpbd_tear,watery_gpu}`, `examples/flint_{threadfit,watery}` |
| **Procedural Audio, TTS & Music** | `flint-audio-music` | `audio`, `cycles`, `ml.{kokoro,magenta_rt}` |
| **Dual Human + RL Games** | `flint-game-anything` | `ai.agent_env`, `flint game` |
| **Scroll-Driven 3D Walk-In Sites** | `flint-walk-in` | `examples/flint_walkin` |
| **Pure-Mojo WASM + WebGPU Shipping** | `flint-webgpu-deploy` | `tools/sketch_wasm.py`, strict WGSL & Netlify deploy |
