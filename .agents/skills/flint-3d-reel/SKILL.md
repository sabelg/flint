---
name: flint-3d-reel
description: Phased, verification-driven Pure-Mojo 1.2 workflow for building 3D product render reels, staged exploded-view mechanical explainers, chroma-plate alpha cutouts, and seamless motion loops in Flint Engine v5 (`render_reel`, `exploded_view`, `motion_prep`, `flint reel`).
---

# Flint 3D Render Reel, Exploded View & Motion Prep (`flint-3d-reel`)

Clean-room 100% Pure Mojo 1.2 adaptation of `open-3d-skills` (`render-reel`, `exploded-view`, `alpha-cutout`, `motion-assets`) for Flint Engine v5 — zero Node, Three.js, OpenCV, Playwright, or FFmpeg dependencies.

## 1. Workflow Phases

### Phase 1 — Plan & Study Pacing (`analyze-beats`)
Before rendering a multi-pass product reel, analyze the target pacing curve:
```bash
flint reel presets
flint reel analyze-beats torus --frames 32 --fps 24 --timeline build/beats_timeline.png
```
Inspect the JSON `beats` payload:
- `cuts`: automatic frame indices where inter-frame motion spikes past `cut_threshold`.
- `shots[*].pacing`: `"steady"`, `"accel_into_cut"`, or `"ease_out"` per shot.
- `timeline.png`: motion energy (white), luminance (yellow), colourfulness (orange), and cut markers (crimson).

### Phase 2 — Build Multi-Pass 3D Product Reel (`render`)
Render a code-built procedural/CAD mesh or workspace `.glb` through all 4 deterministic studio passes:
1. **Pass 0 (`coral_hero`)**: Coral studio light-box hero orbit + rim light.
2. **Pass 1 (`mono_mirror`)**: Monochrome studio with vertical mirror-floor reflection & HUD ticks.
3. **Pass 2 (`finish_scan`)**: Locked-camera scan-line finish swap (cobalt / obsidian / crimson / alabaster / tangerine / graphite) + frosted glass spec slab.
4. **Pass 3 (`wire_dust`)**: Progressive wireframe draw-on → radial particle dust burst → solid reformation.

```bash
flint reel render torus --width 256 --height 192 --fps 24 --frames 32 \
  --gif build/product_reel.gif \
  --y4m build/product_reel.y4m \
  --html build/product_reel.html \
  --beats build/beats.json \
  --timeline build/timeline.png
```

In Studio MCP, call `studio.render_product_reel` with `preset` (or workspace-sandboxed `glb_path`) and optional `gif_out`, `y4m_out`, `html_out`, `beats_out`, `timeline_png_out`.

### Phase 3 — Staged Exploded-View Mechanical Explainer (`explode`)
Structure mechanical assemblies as staged `AssemblyPart` items (`flint.studio.exploded_view`):
- `stage = 0` (`is_shell = True`): Outer housings/covers lift off-axis first.
- `stage = 1`: Caps, end shields, and fasteners slide out once stage 0 reaches 50%.
- `stage = 2`: Internal stator windings, gears, and rotor shafts slide out last.
- Side-margin callout placement (`solve_non_overlapping_callouts`) guarantees zero box-box overlap and zero occlusion of the 3D silhouette.

```bash
flint reel explode motor --t 0.85 --xray 0.35 --cut 0.15 \
  --png build/motor_exploded.png --html build/motor_exploded.html
```
The exported offline HTML viewer honors `?explode=0..1&cut=1&xray=1` URL parameters.

### Phase 4 — Transparent Cutouts & Seamless Loop Verification (`key-alpha` / `loop-check`)
- **Chroma-Plate Alpha Keying (`flint.studio.motion_prep`)**: `estimate_key_plate_color` + `key_chroma_frame` performs per-frame plate estimation, spill suppression, and exact foreground edge unmixing ($C_{\mathrm{fg}} = (C - (1-\alpha)C_{\mathrm{bg}})/\alpha$). `pack_stacked_alpha_frame` emits Safari/universal stacked-alpha sheets.
- **Seamless Loop-Point Verification**: `find_best_loop_window` scores pairwise RGB L1 + edge-gradient distances across frames to pick the cleanest `(start, end)` seam; `apply_loop_crossfade` blends tail-to-head with raised-cosine weights.

```bash
flint reel key-alpha --png build/keyed_rgba.png --stacked-png build/keyed_stacked.png
flint reel loop-check --frames 24 --min-len 8
```

## 2. Verification Gate
Run before finishing any reel or exploded-view change:
```bash
pixi run mojo build -I src -I tests -O3 --fp-mode contract=off --Werror \
  tests/test_flint_v5_render_reel.mojo -o build/test_flint_v5_render_reel \
  && ./build/test_flint_v5_render_reel
```
