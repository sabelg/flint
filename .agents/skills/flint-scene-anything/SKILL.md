---
name: flint-scene-anything
description: Reconstruct real-world rooms and spaces from short phone videos or photos into true-scale, editable 3D Flint scenes (zero Blender/FFmpeg required). Enforces measure-first metric calibration (tile joints, door frames, tabletops), explicit MEASURED vs ESTIMATED object provenance labeling, matched camera trajectory & exposure/sun lighting, and GLB/OBJ/Manifest export using Pure-Mojo 1.3 + MAX 26.8 GPU.
---

# Flint Scene-Anything — Measure-First True-Scale Video-to-Editable-3D Skill

Use this skill whenever the user wants to reconstruct a real-world interior, storefront, kitchen, cafe, studio, or outdoor space from phone video or photos into **true-scale, individually selectable & editable 3D geometry** — rather than an uneditable neural field.

## Core Principles (Measure First, Model Second)
1. **Metric Anchor Calibration First:** Always anchor global scene scale to known physical features before emitting geometry — floor tile grids (`30×30 cm` / `60×60 cm`), standard doors (`205 cm`), dining tables (`75 cm`), kitchen counters (`90–92 cm`), or user-supplied tape measurements.
2. **Explicit Provenance Labeling (`MEASURED` vs `ESTIMATED`):** Tag every reconstructed object in the scene manifest and visual audit view:
   - `MEASURED`: Directly triangulated from multi-view tracked corners/edges/tile joints with residual `< 2.5 cm`.
   - `ESTIMATED`: Inferred behind occlusions, backsides, or upper ceiling fixtures (`±4–6 cm` prior).
3. **Matched Camera Path & Relightable Exposure:** Solve the 24-frame camera trajectory and match reference footage luminance/EV + key-light direction while keeping all objects selectable, movable, scalable, and relightable.
4. **100% Pure Mojo + Local Execution ($0 Cloud Cost):** Zero Blender 5, zero FFmpeg, zero external JS frameworks.

## Engine Modules & Verification
- **Native MAX 26.8 GPU Kernels:** `src/flint/vision/scene_anything_gpu.mojo`
  - `_sa_metric_triangulate_kernel`: Parallel 2-ray metric triangulation & tile-scale calibration.
  - `_sa_plane_classify_kernel`: Parallel architectural plane & `MEASURED`/`ESTIMATED` provenance classifier.
  - `_sa_photometric_match_kernel`: Parallel reference footage luminance/EV exposure matching.
- **GB10 GPU Verification Command:**
  ```bash
  pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror tests/test_flint_v5_scene_anything_gpu.mojo -o build/test_sa && ./build/test_sa
  ```
- **Live Browser Studio:** `examples/flint_scene_anything/` (`https://flint-scene-anything.netlify.app`)

## Required Deliverables
- Reconstructed editable 3D scene exported as **GLB 2.0**, **OBJ**, and **Measured Scene Manifest JSON** listing every object's `W × H × D (cm)`, `provenance` (`MEASURED` | `ESTIMATED`), and solved camera poses.
- Visual verification in both **Matched Lighting** and **Provenance Audit** modes with `0` unverified geometry overlaps.
