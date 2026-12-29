---
name: flint-arch-studio
description: Pure-Mojo 1.2 Architectural Studio workflow for 3D zoning envelopes, workplace space programming, IBC occupancy/egress checks, hidden-line-removed axonometric thinline SVG/DXF sheets, and 1:1 CSI MasterFormat BOM/DXF quantity takeoffs in Flint Engine.
---

# Flint Architectural Studio (`flint-arch-studio`)

> Practice methodology and governance rules adapted from the MIT-licensed [AlpacaLabsLLC/skills-for-architects](https://github.com/AlpacaLabsLLC/skills-for-architects) ("Arch Studio"), executed natively in 100% Pure Mojo 1.2 via Flint's B-Rep, Floorplan, DXF, and Scan-to-CAD engines (zero Rhino/Node/Python dependencies).

## Governance Rules
Always follow [RULES.md](RULES.md) before authoring or reporting architectural deliverables:
1. **Requirements before modeling**: state target dimensions, setbacks, FAR, clearances, and code citations up front and verify with `arch.verify_requirements`.
2. **Units & dual precision**: Flint native geometry is **metres (Y-up)**; STEP/DXF CAD deliverables default to **millimetres (Z-up for STEP, 2D mm for DXF)**. State units on every number.
3. **1:1 quantity integrity**: every modeled element lands in **exactly one** BOM line (`one_to_one_verified: true`), and unmodeled scope (fasteners, MEP rough-in, finishes) is listed explicitly with reasons.
4. **Professional review disclaimer**: every zoning, code, occupancy, or takeoff deliverable must preserve the preliminary-design disclaimer for licensed architect/engineer sign-off.

## Core Workflows

### 1. 3D Zoning Envelope & Massing Compliance
```json
arch.zoning_envelope({
  "district_code": "R7A-Contextual",
  "lot_width_m": 24, "lot_depth_m": 30,
  "front_setback_m": 3.0, "rear_setback_m": 6.0,
  "base_height_m": 15.0, "max_height_m": 24.0,
  "upper_stepback_front_m": 3.0, "max_far": 4.0,
  "check_source": "scan",
  "out_step": "outputs/zoning.step", "out_glb": "outputs/zoning.glb"
})
```
CLI: `flint arch zoning --district R7A --lot-w 24 --lot-d 30 --far 4.0 --out-step build/zoning.step`

### 2. Workplace Space Program → Validated Floorplan + Occupancy/Egress
```json
arch.space_program({
  "project_name": "StudioHQ", "headcount": 48,
  "seat_sharing_ratio": 1.15, "floor_height_m": 3.2,
  "out_dxf": "outputs/plan.dxf", "out_svg": "outputs/plan.svg", "out_glb": "outputs/greybox.glb"
})
```
Then run `arch.verify_requirements({})` to verify ceiling height (IBC 1208.2), clear door width (ADA 404.2.3), 100% BFS room connectivity, circulation ratio, and Tier-1 geometry cleanliness.

### 3. Hidden-Line-Removed Axonometric Thinline Vector Sheet
Generates architectural lineweights (`A-CUT` 0.50 mm, `A-OUTLINE` 0.35 mm, `A-CREASE` 0.18 mm, `A-HIDDEN` 0.12 mm dashed) directly from `zoning`, `scan`, or any B-Rep preset:
```json
arch.axon_sheet({
  "source": "zoning", "azimuth_deg": 45, "elevation_deg": 35.264,
  "has_cut_plane": true, "cut_y_m": 12.0,
  "out_svg": "outputs/axon.svg", "out_dxf": "outputs/axon.dxf"
})
```
CLI: `flint arch axon --preset polysolid_room --cut-y 1.2 --out-svg build/axon.svg --out-dxf build/axon.dxf`

### 4. 1:1 Architectural BOM & DXF Quantity Takeoff
```json
arch.bom_takeoff({
  "source": "scan",
  "out_csv": "outputs/bom.csv", "out_json": "outputs/bom.json"
})
```
For DXF symbol/block counts with position evidence: `arch.bom_takeoff({"dxf_path": "outputs/plan.dxf"})`.

### 5. Sync to Live Flint Studio Scene
`arch.sync_to_scene({"include_zoning": true, "include_program": true})` materializes watertight B-Rep envelopes and 3D floorplan greyboxes directly into Studio ECS + `ScalableRenderer` with Undo/Redo.
