---
name: flint-scan-to-bim
description: Unified MapAnything (MAX 26.8 GPU) -> Scan-to-BIM living semantic graph, honest provenance tracking, IBC/MEP validation, IFC4.3/OBJ export, and local-first Flint BIM MCP workflow in 100% Pure Mojo 1.3.
---

# Flint Scan-to-BIM & Local-First BIM MCP Skill

Use this skill when reconstructing metric 3D scans into editable architectural/MEP building graphs or driving `FlintBimMcpServer` (`flint.bim.mcp_server`) from an AI agent.

## Core Principles
1. **Honest Provenance:** Always tag nodes with one of `measured`, `inferred`, `unknown`, or `proposed`. Never silently overwrite a `measured` `NODE_SCAN` reference layer when inferring walls/slabs/columns.
2. **Fidelity Order:** Extract & validate **geometry (slabs/walls/columns)** → **openings (doors/windows/skylights)** → **MEP (ducts/pipes/HVAC/solar)** → **final rendering/export**.
3. **Single Scene Authority:** All manual edits and MCP tool calls (`bim.create_node`, `bim.update_node`, `bim.delete_node`, `bim.undo`, `bim.redo`) write attributable, reversible transactions to `BimSceneAuthority`.

## Workflow
1. **Reconstruct Scan (MAX 26.8 GPU):** Run `MapAnythingModel.infer_multiview(...)` (`flint.ml.map_anything_net`) and ingest via `ingest_map_anything_scan(...)` (or MCP `bim.ingest_scan_points`).
2. **Infer Building Geometry:** Call `extract_building_from_scan(...)` (or MCP `bim.extract_scan_to_bim`) to infer `site → building → level → slab / ceiling / walls / columns` with per-wall point-to-plane RMSE.
3. **Author & Enrich:** Add openings (`door`, `window`, `skylight` with valid `host_id`) and MEP/exterior nodes (`duct_segment`, `pipe_segment`, `pipe_trap`, `solar_panel`, `gutter`, `robot`) via MCP `bim.create_node`.
4. **Validate & Export:** Run `bim.validate` (IBC headroom ≥ `2.286 m`, ADA door width ≥ `0.81 m`, opening hosts, hard MEP-vs-structural AABB clashes, scan drift ≤ `50 mm`) and export via `bim.export_ifc` (ISO-10303-21 IFC4X3 with `Pset_FlintProvenance`) or `bim.export_obj`.
