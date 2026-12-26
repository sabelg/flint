---
name: flint-visualize
description: Phased, verification-driven workflow for building interactive 3D mechanical CAD cutaways and Braun/Rams 2D tactile explainers in 100% Pure Mojo 1.2 for Flint Engine v5 (`cad_kit`, `explainer`, `explainer_html`, `explainer_qa`, `flint visualize`).
---

# Flint Visualize — Interactive 3D Cutaway & Tactile Explainer Skill

Adapted from **Aaryan1524/Visualize** (MIT License) for **Flint Engine v5 (100% Pure Mojo 1.2, zero Node/Three.js)**.

> CLI examples below use the global `flint` command (fallback if not on `PATH`: `python3 tools/flint_cli.py <cmd>`).

## 1. Engine Routing
Always route the prompt first with `route_explainer_topic(prompt)` (`flint visualize route "<topic>"`):
- **Engine A (`EXPLAINER_ENGINE_CAD_3D`)**: Every physical machine, engine, optical/fluid/thermal device, hardware assembly, or biological organ. Built with `flint.procedural.cad_kit` primitives (`cad_cutaway_cylinder`, `cad_blade_ring`, `cad_combustor_ring`, `cad_shaft`, `cad_pipe_elbow`, `cad_helical_spring`, `cad_spur_gear`, `cad_piston_plunger`, `cad_flow_ribbon`, `cad_box_plate`, `cad_base_mount`).
- **Engine C (`EXPLAINER_ENGINE_TACTILE_2D`)**: Algorithms, data structures, rendering/ECS pipelines, protocols, and distributed systems. Built with `TactileNode` milled-rail layouts.

## 2. Non-Negotiable Engineering Guardrails
1. **Real-World Reference Grounding**: Record a concise `verified_architecture` block in `ExplainerDeck` documenting real component order, load/flow path, and 3–5 canonical operating numbers before writing any geometry or simulation math.
2. **4-Token Monochrome Clay Color Lock**: Structural hardware (`is_force=False`) may ONLY use `clayLight`, `clayMid`, `clayDark`, or `graphite`. Saturated accents (`orange`, `cobalt`, `ember`, `teal`, `gold`) are reserved exclusively for active `focus_part_ids` highlights and physical force/flow volumes (`is_force=True`).
3. **Single-Source-of-Truth `SimModel`**: Telemetry readouts, What-If variant comparisons, and *Now You Try* challenge predicates MUST all evaluate through `evaluate_explainer_sim(deck, params)` so displayed numbers never drift from the model.
4. **Dim & Illuminate Focus**: Every `ExplainerStep` lists 1–4 valid `focus_part_ids` resolved by `resolve_dim_and_illuminate` so background hardware dims to translucent clay while the active mechanism stands out.

## 3. Mandatory Verification Gate
Before presenting any explainer to the user:
1. Run the Pure-Mojo QA gate:
   ```bash
   flint visualize qa <preset>
   ```
   Confirm `color_lock_ok`, `focus_ids_ok`, `sim_finite_ok`, `variant_separation_ok`, `challenge_solvable`, and `layout_non_overlap_ok` are all `true`.
2. Export the standalone offline HTML5 explainer:
   ```bash
   flint visualize export-html <preset> --out build/<preset>.html
   ```
3. When reviewing complex custom explainers, spawn two fresh-context read-only reviewers (one for domain/physics accuracy, one for framing/aesthetics) before sign-off.
