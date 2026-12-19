---
name: flint-unrender
description: Layered S0–S5 photo/video-to-code inverse-rendering workflow in 100% Pure Mojo 1.2 for Flint Engine v5 (`Stage3D`, `unrender_fit`, `part_mating`, `qa_score`, `agent_batch`, Vulkan & WebGL2).
---

# Flint Unrender — Photo / Video to Pure-Mojo Scene Code

Rebuild any reference photograph or video clip as **100% Pure Mojo 1.2 scene code** in Flint Engine v5 (`Stage3D` + Vulkan + WebGL2 Art Gallery). Scene code is the single source of truth; every layer is verified quantitatively before advancing to the next.

## Layered Gated Stages (Do Not Skip Ahead)

| Stage | Goal | Flint Verification Gate |
|---|---|---|
| **S0 · Camera** | Solve lens FOV, pitch, roll, yaw & metric height from the photo | `solve_camera_from_vanishing_points` + `project_world_to_pixel` (`flint.render.unrender_fit`) |
| **S1 · Layout** | Place every building, street, terrain terrace & prop as metric boxes | Compare reference camera silhouette via `score_silhouette_masks` (`flint.render.qa_score`) |
| **S2 · White Geometry** | Sculpt real construction part-by-part; inspect **off-photo angles** & eye-level paths | `check_assembly_mating` (`flint.procedural.part_mating`) + `audit_walk_clearance` (`flint.render.unrender_fit`) + `inspect_mesh_topology` (`flint.assets.retopo_bake`) |
| **S3 · Lighting & Atmosphere** | Fit sun/sky/lamp intensities and distant haze extinction `β` | `fit_light_basis_nnls` + `fit_aerial_extinction` (`flint.render.unrender_fit`) |
| **S4 · Materials & Post** | Procedural 512² PBR textures (albedo/normal/ORM), exposure, tonemap & bloom | `rank_image_residuals` (`flint.render.unrender_fit`) — fix worst `(row, col)` cells until global RMSE converges |
| **S5 · Delivery** | Native Vulkan keyframes, interactive WebGL2 gallery bake & `--Werror` compile | `-O3 --fp-mode contract=off --Werror`, zero console/page errors in WebGL2 |

## Core Rules
1. **Code is the single source of truth** — never hand-patch binary meshes; parameterize every building, street, terrace, light, and camera in `.mojo`.
2. **Always check off-photo & eye-level views** — render side, rear, and first-person corridor shots (`--tour-shots`) and run `audit_walk_clearance` so backs, overhangs, and stairs never clip or float.
3. **Measure before guessing** — run `rank_image_residuals`, `score_silhouette_masks` (`suggested_patches`), and `fit_light_basis_nnls` to drive targeted edits instead of random trial-and-error.
4. **Stay 100% Pure Mojo 1.2** — zero Blender/Cycles/C++ wrapper dependencies; follow `AGENTS.md` syntax and `--Werror` rules.
