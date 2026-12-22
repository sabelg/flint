---
name: flint-3d-modeling
description: Phased, verification-driven workflow for building parametric, modular, and AI-refined 3D game assets in 100% Pure Mojo 1.2 for Flint Engine v5 (`model_recipe`, `sdf`, `subd`, `arch_kit`, `part_mating`, `retopo_bake`, `miku`, `direct3d_v3`, `qa_score`).
---

# Flint 3D Asset Authoring Workflow (3-Phase Verified Loop)

Follow this disciplined three-phase workflow whenever authoring procedural props, modular architecture kits, weapons, vehicles, or AI-refined 3D assets in Flint Engine v5. Do not jump straight to final materials before geometry, scale, and part mating pass automated checks.

## Phase 1 — Silhouette Blockout & Metric Envelope
1. **Anchor real-world dimensions first** (meters, Y-up, right-handed; feet/base resting cleanly on `Y = 0` unless intentionally embedded).
2. **Build primary volumes** using Flint's native procedural builders:
   - Parametric & modular recipes: `flint.procedural.model_recipe`, `flint.procedural.shapes`, `flint.procedural.loft_bevel`, `flint.procedural.arch_kit`, `flint.procedural.subd`, or `flint.procedural.sdf`.
   - Or single-image coarse start: `flint.ml.vecshape` (`sample_velocity` → `decode_vecset_to_mesh`).
3. **Gate Phase 1 before adding details:**
   - Verify bounding-box scale envelope (`max_extent_m`) and watertightness via `inspect_mesh_topology` (`flint.assets.retopo_bake`).
   - Optionally capture multi-angle ortho views (`flint.render.model_review`) and check silhouette IoU via `score_silhouette_masks` (`flint.render.qa_score`).

## Phase 2 — Secondary Architecture & Part Mating Verification
1. **Add functional sub-parts** (handles, guards, hinges, brackets, windows, turrets, rigging sockets) as distinct named `NativeMesh` parts before merging.
2. **Enforce geometric fit contracts** with `flint.procedural.part_mating`:
   - `MatingContract.flush(a, b, tol=0.015)` for static seams (zero floating gaps, zero interpenetration).
   - `MatingContract.clearance(a, b, min_c, max_c)` for moving/hinged parts (doors, lids, wheels).
   - `MatingContract.socket(a, b, min_e, max_e)` for embedded joints (pilings in plinths, tangs in hilts).
3. **Auto-remediate failures before rendering:**
   - Run `check_assembly_mating(parts, names, contracts, require_watertight=True)`.
   - If any contract fails, apply `translate_mesh(part_b, res.suggested_translation)` (or adjust the parametric offset) and re-check until `report.passed == True` (`report.to_json(compact=True)`).
4. **Optional high-detail sculpting:**
   - Refine coarse geometry in native sparse SDF space via `flint.ml.direct3d_v3.refine_coarse_mesh` (MIT-only; never use non-commercial image preprocessors).

## Phase 3 — Retopology, UV AutoPack, PBR Baking & Final QA
1. **Game-ready mesh & skinning:**
   - Decimate high-poly meshes with `retopo_mesh` (`flint.assets.retopo_bake`, enabling `joint_protect > 0` for rigged characters).
   - Bind modular armor/clothing with `transfer_skin_weights` or rigid weapons with `attach_rigid_to_bone` (`flint.anim.apparel_transfer`).
2. **UV packing & texture baking:**
   - Pack clean non-overlapping UV islands with `autopack_mesh_uvs` (`flint.ml.miku`).
   - Bake tangent-space Normal, Base Color, and hemisphere AO maps from high-poly to low-poly via `bake_maps` (`flint.assets.retopo_bake`), or project & 3D-inpaint multi-view PBR Albedo + ORM maps via `build_view_sampling_plan` → `composite_pbr_views` → `inpaint_uv_atlas_3d` (`flint.ml.miku`).
3. **Batch & Visual Sign-Off:**
   - Chain multi-step pipelines through `BatchPipeline` (`flint.devtools.agent_batch`) using `only_if_pass="@qa"` gates and SHA-256 caching.
   - Verify with `--Werror` (`-O3 --fp-mode contract=off --Werror`) and visually inspect rendered views from eye-level and hero angles before finishing.
