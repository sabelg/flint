---
name: flint-scan-to-cad
description: Clean-room Pure-Mojo 1.2 Scan-to-CAD Drone Harness workflow for inspecting, measuring, segmenting, reconstructing, and certifying real-world 3D scans (PLY/PCD/GLB) into exact B-Rep CAD (STEP AP214, DXF, GLB, Studio ECS) in Flint Engine.
---

# Flint Scan-to-CAD Drone Harness (`flint-scan-to-cad`)

## Purpose
Turn real-world 3D point clouds (`.ply`, `.pcd`) or scanned meshes (`.glb`) into verified, watertight, editable **B-Rep CAD** (`BRepSolid`, ISO 10303-21 `.step`, orthographic `.dxf`, `.glb`, and live Flint Studio entities) using 100% Pure Mojo 1.2 — zero Node/Python/C++ dependencies.

## Core Loop
**Observe → Navigate → Measure → Mark Region → Reconstruct → Evaluate Fit → Export**

1. **Load & Frame the Scan**
   - Studio MCP: `scan.load({path: "scans/room.ply"})` or `scan.load({demo: "gabled_building"})`
   - CLI: `flint scan inspect demo:gabled_building --out-png build/scan_iso.png`
2. **Fly the Virtual Inspection Drone**
   - Use `scan.drone_move({preset: "top"|"front"|"side"|"iso", sync_viewport: true})` or explicit `position`/`target`/`azimuth_deg`/`elevation_deg`.
   - Capture perspective or orthographic inspection views with `scan.capture_view({mode: "cloud", orthographic: true, preset: "top", out_png: "build/plan.png"})`.
3. **Pick & Measure Real Coordinates (Never Guess)**
   - Ray-pick exact scan points with `scan.pick_point({u: 0.5, v: 0.5})` (or explicit `origin`/`direction`).
   - Record verified dimensions with `scan.measure({kind: "distance", label: "wall_length", p0: [...], p1: [...]})` or `kind: "angle"`.
4. **Mark Inspect & Exclude Regions**
   - Isolate a wall, roof slope, slab, or mechanical feature with `scan.mark_region({id: "north_wall", mode: "inspect", volume_kind: "aabb", min: [...], max: [...]})`.
   - Exclude clutter/noise/ground with `mode: "exclude"` and a `reason` so excluded points are omitted from fitting and `scan.evaluate_fit`.
5. **Reconstruct Editable B-Rep CAD**
   - Fit directly from scan regions via `scan.fit_primitive({kind: "plane"|"obb"|"cylinder", region_id: "...", commit_solid: true})`.
   - For architectural slabs/walls with doors or windows, use `scan.add_cad_solid({kind: "slab_with_openings", outer_loop: [...], hole_loops: [[...]], height: ...})` anchored to measured coordinates.
6. **Verify Against the Original Scan**
   - Run `scan.evaluate_fit({tolerance_m: 0.03})` (BVH point-to-CAD RMS/p95/inlier fraction + CAD surface coverage).
   - Run 4-view silhouette registration QA via `scan.capture_view({mode: "registration_qa", out_png: "build/overlay.png"})`.
   - Do not claim reconstruction success until `passed: true` or residual deviations are reported explicitly.
7. **Sync & Export Deliverables**
   - Materialize into Flint Studio ECS: `scan.sync_to_scene({})`.
   - Export CAD deliverables: `scan.export_cad({out_step: "build/part.step", out_glb: "build/part.glb", out_dxf: "build/plan.dxf", out_json: "build/report.json"})`.
   - Or headless CLI one-shot:
     ```bash
     flint scan reconstruct demo:gabled_building --mode auto \
       --out-step build/gabled.step --out-glb build/gabled.glb \
       --out-dxf build/gabled_plan.dxf --out-png build/gabled_overlay.png
     ```
