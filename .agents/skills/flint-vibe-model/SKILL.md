---
name: flint-vibe-model
description: Dual-track aesthetic & technical quad-mesh character modeling workflow in Pure Mojo 1.3 for Flint Engine v5 (`vibe_model_qa`, `flint vibe`, Studio MCP v2 `mesh.vibe_qa`). Enforces quad-first edge-loop discipline, protected-region locking across modeling rounds, honest tri-state (`pass`/`fail`/`degraded`) 10-defect topology audits, per-island 3-ray parity shell checks, rear-profile `+Y` hair silhouette checks, pose rigidity & contact-interval audits, and cross-round NDC `fit_view` camera locks.
---

# Flint Dual-Track Vibe-Modeling Workflow (`flint-vibe-model`)

This skill adapts OpenVibeModel's orthogonal, dual-track modeling methodology directly to **Flint Engine v5** (Pure Mojo 1.3 `SubdCage` / `VibePolyMesh`, `flint vibe`, and Studio MCP v2 `mesh.vibe_qa`).

## Core Principles

1. **Quad-First Editable Topology**:
   - Build character heads, bodies, and garments as clean `SubdCage` / `VibePolyMesh` quad cages with concentric facial loops (eye orbit, lip/muzzle loop, ear root) and controlled 3-/5-valent poles kept off deformation creases.
   - Maintain bilateral X-symmetry (`symmetry_max_error_mm < 0.05 mm`) during base modeling before asymmetric styling.
   - Keep rigid accessories (badges, buckles, armor plates, visors) as separate islands with 100% single-bone binding so pose deformation produces `0.00 mm` edge drift.

2. **Protected-Region Locking Across Rounds**:
   - Tag verified facial / proportion vertices with `mesh.mark_protected(vi)` and store the baseline `reference_positions` snapshot before editing secondary parts (hair, wardrobe, accessories).
   - Every round must verify `protected_region_drift_mm == 0.0` (unless an edit explicitly unlocks that region).

3. **Honest Tri-State Technical Gate (`pass` / `fail` / `degraded`)**:
   - Never accept a `"degraded"` audit (e.g., `bvh_budget_exceeded` or `ambiguous_parity_rays`) as a pass.
   - All **10 hard defects** must equal `0`:
     1. `isolated_vertices`
     2. `wire_edges`
     3. `nonmanifold_surface_vertices`
     4. `multi_face_edges`
     5. `inconsistent_winding_edges`
     6. `reused_vertex_set_faces`
     7. `short_edges`
     8. `tiny_faces`
     9. `inverted_shells` (per-island 3-ray parity: external inverted shells fail even when aggregate volume > 0; deliberate internal cavities inside a positive outer shell are reported separately as `internal_cavity_shells` and allowed)
     10. `same_island_self_intersections` (BVH splits true fold-throughs from layered `cross_island_intersections`)

4. **Rear-Profile `+Y` Silhouette Gate (`audit_rear_profile`)**:
   - Sweep world-X stations looking down world Z across head (`group 0`) and hair (`group 1`).
   - Require `exposed_head_stations == 0` (`hair_coverage_pct == 100%`) so the cranium never pokes through the rear hair silhouette.

5. **Pose, Rigidity & Contact-Interval Gate (`audit_pose_rigidity`)**:
   - Verify `dep_cycles == 0` (Kahn DAG cycle check), `rigid_violations == 0` (`max_rigid_edge_drift_mm <= 0.05 mm`), `joint_limit_violations == 0`, `max_foot_slide_mm <= 1.5 mm`, and `max_floor_penetration_mm <= 1.0 mm` across all contact intervals.

6. **Aesthetic Track & Cross-Round Camera Framing Lock (`fit_view_ndc`)**:
   - Evaluate proportions with telephoto presets (`85mm` / `150mm` / `300mm`) and bottom-aligned `ortho` sheets using iterative vertex-accurate NDC `fit_view` (`clipped_verts == 0`, target fill `0.86`).
   - Persist camera lock JSON & `parts_color` ID palette to `workspace.json` so Round `N+1` renders pixel-exact before/after framing comparisons.

## CLI & Studio MCP v2 Commands

```bash
# Run full dual-track Pure-Mojo QA suite (quad + rear + pose + studio lock)
flint vibe all
flint vibe quad
flint vibe rear
flint vibe pose
flint vibe studio --dir ./board

# Direct 41-op CAD/QA CLI bridge
flint cad v6 vibe-qa all --dir ./board
```

- **Flint Studio MCP v2 Tool**: `mesh.vibe_qa` (`{"mode": "quad"|"rear"|"pose"|"studio"|"all", "out_dir": "..."}`).
- **Pure-Mojo API**: `flint.procedural.vibe_model_qa` (`poly_mesh_from_subd_cage`, `audit_quad_mesh`, `audit_rear_profile`, `audit_pose_rigidity`, `fit_view_ndc`, `parts_color_palette_json`).
