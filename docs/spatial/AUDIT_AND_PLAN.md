# Flint spatial platform: consolidated audit and implementation plan

Date: 25 December 2026. Branch: `feature/spatial-twin-20261225` (worktree `/home/user/flint-spatial`), created from `feature/automotive-reality` at `0d3b873a`.

Sources: four read-only audits run today (automotive reconstruction, terrain and survey, platform/API/Studio, datasets and tools), the 20 December audit in `/home/user/FLINT_AUDIT`, and direct inspection. No test, build or reconstruction was run today; "recorded" means an earlier log or document says so.

Status labels: **Verified** (existing, with a saved real output), **Tested** (has unit tests), **Experimental**, **Planned**, **Blocked: data**, **Blocked: hardware**.

## 1. Where the work lives

- `feature/automotive-reality` contains `main`, `tweak-panel`, the platform, Studio capture, survey, volumetric, reality-capture and automotive-ultra branches. It is the most complete base, and it is **not on the GitHub remote**.
- The live Studio launcher serves release `0d3b873a`; the platform services run from `/home/user/flint-platform` (`6ca069fb`). Neither is touched by this branch.
- Outside that branch:
  - `/home/user/flint-v37-integration/tools/drone`: **untracked**, the strongest accuracy work (checkpoint scoring, DSM change, survey uncertainty). Its Python environment is gone, so it does not run as-is.
  - `src/flint/vision/sfm_gpu.mojo` on `upgrade/v37-max26.8`: Mojo GPU matching, triangulation, PatchMatch and bundle adjustment. Outline read only.

## 2. What exists

The reconstruction stack is Python and JavaScript around external engines. It is not a native Mojo pipeline.

| Capability | Status | Implementation |
|---|---|---|
| Resumable, checksummed capture upload; folder import with hash de-duplication | Tested | `tools/studio_capture/{bridge,ingest,library}.py` |
| Video keyframe selection, SRT/GPX telemetry | Tested | `tools/studio_capture/prepare.py`, `tools/platform/pipelines.py` |
| Aerial SfM, dense cloud, DSM, DTM, orthophoto, textured mesh | Verified on El Hoyo (134/134 cameras) | ODX Docker image, digest-pinned, via `tools/studio_capture/worker.py`; resumable, cancellable |
| Contours, slope, flow direction, confidence flags | Tested | `tools/studio_capture/{cartography,survey_grid}.py` |
| Distance, area, profile, cut/fill; GeoJSON, DXF, CSV, GeoTIFF export | Tested (analytic check recorded) | `measure.js`, `survey_export.py` |
| Ground control input | Experimental: file is passed to ODX, no run has used it | `worker.py` |
| Independent checkpoint RMSE | Experimental, outside the branch | `tools/drone/checkpoints.py` (untracked); `tools/platform/aerial.py` |
| Object SfM and dense | Experimental | COLMAP 3.13 CUDA wrappers in `tools/platform/{pipelines,dense}.py` |
| Gaussian splat training | Experimental; trainer crashes intermittently | Brush (debug build) via `tools/platform/training.py` |
| Splat, mesh and terrain web viewers; walk/fly; view-driven terrain tiles | Verified in browser (recorded) | `tools/platform/web/viewer.js`, `tools/studio_capture/*.js`, Three.js |
| REST API with keys, scoped tokens, viewer tickets, per-app isolation, audit | Tested (7 tests) | `tools/platform/api.py` (FastAPI, OpenAPI at `/v1/openapi.json`) |
| Durable job queue with priority, de-duplication by spec, checkpoints, sandboxing | Tested | `tools/platform/{worker,store}.py` (SQLite) |
| Studio workspace: projects, Reality Capture, Terrain, Architecture, Automotive layouts | Verified (recorded) | `tools/studio_capture/workspace.html` |
| RGB-D vehicle reconstruction (mesh, atlas, splats, pose refinement) | Verified on one public capture | `tools/automotive/reality/` |
| COLMAP/TUM I/O, WGS84/ENU, 3D Tiles, paged terrain, splat renderer | Tested | Mojo: `sfm_io`, `city_gis`, `stage_tiles3d`, `terrain_graph`, `aaa_3dgs` |
| Depth models (Depth Anything, MoGe-2) | Experimental | `src/flint/ml/depth/`; the `flint-models/depth` link is broken |

## 3. What is missing

1. **No shared spatial data model.** Nothing persists a property as a hierarchy of components with transforms, versions, confidence or neighbour links. The platform has projects, captures and jobs; Studio has flights; they share no identifiers.
2. **No accuracy validation in the live pipeline.** No checkpoint report, no vertical datum handling. ODX quality reports are always skipped.
3. **No ground-controlled capture of our own.** Every accuracy number we have for our own data is a fit to drone GPS.
4. **No incremental update or component alignment.** Each flight is reconstructed whole.
5. **No interior or phone workflow.** No iPhone capture exists on the machine; no native phone-pose path.
6. **No semantic segmentation or editable architectural layer** for terrain or property.
7. **Two backends** (`tools/platform`, `tools/studio_capture`) with different storage, jobs and auth; platform uploads are capped at 64 MiB and not resumable.
8. **Survey analysis is capped at 1536 px** on the long axis; large farms need tiling.
9. **English-only rule is broken** by the platform web UI and some documents, which are in Spanish.
10. **The engine gate was failing** in every recorded run on these branches (`tests/test_hygiene_and_cooker.mojo:461` on this base). Not re-run today.
11. **Storage**: see `STORAGE_AUDIT.md`. 4.9 GB free.

## 4. Capture hardware as evidenced by the files

- **MARK II**: image metadata reads camera `XL706`, firmware `V5.0.6.54`, 7680x5760 JPG (about 21 MB), 10.6 mm, f/2.8. GPS position, altitude, gimbal angles and above-ground altitude are present on every still; GPS accuracy fields are zero and there is no RTK flag. This is not the 20 MP EVO II Pro V3 sensor; the exact sensor size still has to be confirmed against the manual for this unit.
- Autel's gimbal pitch tag reads about 0 for a straight-down image (DJI writes -90), and the embedded focal-length-in-pixels tag is 0, so intrinsics must be self-calibrated.
- The 4K video file carries no telemetry and no sidecar, so video alone gives neither scale nor position.
- Mission planning: the Autel Explorer app offers rectangular and polygon missions with altitude/GSD, speed, overlaps, course angle and double grid; resuming after a battery swap requires current firmware. Oblique mission settings are not yet confirmed.
- **iPhone**: model unknown; no capture on disk. LiDAR and ARKit availability cannot be stated until the model is known.
- **No DNG, HEIC, flight log or ground control** exists on the machine.

## 5. Existing datasets and what each is good for

| Dataset | Content | Use | Limits |
|---|---|---|---|
| **El Hoyo Court** (ours) | 134 stills, 35 m above ground, single-direction nadir grid, about 89% forward / 85% side overlap, about 0.5 cm GSD, GPS on all | **First terrain benchmark** (Test A): registration, DSM/DTM, contours, timing, storage, repeatability between profiles | No ground control or measured distances, so only relative results. Mission interrupted, west side cut off. No obliques or cross-grid. Shutter 1/20 to 1/30 s. 28% of the analysis area has no ground height |
| **Houses video** (ours, `MAX_0004.MP4`) | 123 s of 4K oblique video | Exterior video-ingest test | No telemetry; 86 frames split into two components; no scale |
| **Farm video** ("Video from Alberto") | 1024x576 messaging-app video | None for measurement | Recompressed, no GPS; earlier run supported only about 7% of ground cells |
| EuroSDR Wards Hill (public) | 500 photos, 47 surveyed checkpoints | **Validates the accuracy tooling** against real survey points (recorded 0.96 cm / 1.38 cm RMSE with an RTK drone) | Not our drone; does not transfer to our captures |
| Aukerman (public) | 77 photos with GPS, plus a 1 m USGS elevation raster | No-RTK accuracy baseline (recorded 3.12 m horizontal, 12.07 m vertical against held-out camera GPS) | Not ours |
| Brighton Beach (public) | 18 photos | Fast smoke test | Tiny |
| 3DRealCar Honda (public) | 149 iPhone RGB-D frames | Automotive regression | Vehicle only |

**There is no usable capture of the farm.** El Hoyo is the only suitable real dataset of ours, and it can demonstrate the pipeline but not metric accuracy.

## 6. Architecture direction

One engine, one data model, three product views (Terrain, Property, Design), plus Automotive as an existing fourth view.

- **Keep** ODX for aerial photogrammetry and COLMAP for close-range, behind a common job interface. Both run on this machine today. ODX is AGPL-licensed and used as a separate container; that boundary must stay, and it needs your sign-off before any commercial deployment.
- **Converge on `tools/platform`** as the API and job service; port Studio's resumable ingest and the ODX worker into it as a job type. Develop against a separate data directory, never the live one.
- **Spatial data model** (the highest-priority missing foundation):
  - `Project` (type, CRS, vertical reference, origin) -> tree of `Component` (id, kind, parent, local-to-parent similarity transform, bounds, confidence, neighbours).
  - `CaptureSession` (device, time, file manifest with hashes) linked to components.
  - `Reconstruction` (job, inputs by hash, profile, products) producing immutable `ComponentVersion`s; one is marked current, older ones stay.
  - `Representation` per version: visual (splats or textured mesh), metric (mesh, DSM/DTM), semantic, each carrying the same transform.
  - `Layer` (captured, verified, user-created, AI-generated, inferred, proposed demolition, proposed construction) and `Alternative` for non-destructive design.
  - `ControlPoint` (role: control or checkpoint; source: surveyed, tape, GNSS) and `Boundary` (status: estimated, owner-provided, surveyed).
  - `AccuracyReport` attached to a version: checkpoint RMSE horizontal and vertical, scale error, and a derived minimum defensible contour interval.
- **Hybrid representation**: splats for looking, validated mesh and rasters for measuring, navigation and editing, tied together by the component transform.
- **Storage roots** as in `STORAGE_AUDIT.md` section 5.

## 7. Prioritized plan

| Step | Work | Needs | Evidence when done |
|---|---|---|---|
| 0 | Protect work: commit `tools/drone` to a branch, push the three local-only branches, approve storage recovery | Your approval | Remote shows the branches; 150+ GB free |
| 1 | Spatial data model and storage roots in `tools/platform` (schema migration, component tree, versions, layers, control points), with tests | Nothing | Unit tests; uses negligible disk |
| 2 | Accuracy module: port checkpoint scoring, add scale-bar check, vertical-reference field, contour-interval rule; validate on Wards Hill | Step 0 for `tools/drone` | RMSE reproduced on Wards Hill |
| 3 | ODX as a platform job type with resumable ingest, originals read in place, scratch separated from products | About 40 GB free | El Hoyo Preview re-run through the API, same registration as before |
| 4 | El Hoyo benchmark (Test A): timing, memory, storage, products, honest limits | Step 3 | Benchmark report |
| 5 | Capture manuals for MARK II and iPhone; first mission brief | iPhone model, Explorer app version | Documents |
| 6 | First controlled mission on the farm (cross-grid plus obliques, faster shutter, ground targets, tape-measured distances) | Field work | Checkpoint RMSE on our own data |
| 7 | Incremental components: register a new capture to an existing project, replace one component, keep the rest (Test H) | Steps 1 to 4 | Alignment error report |
| 8 | Property: drone plus phone exterior, then interiors; walkthrough navigation | iPhone captures | Tests C to F |
| 9 | Design layers and alternatives; agricultural inventory and time comparison; API hardening and embedding | Earlier steps | Tests G and later |

Steps 1, 2 and 5 need almost no disk and can proceed now.

## 8. What I need from you (single list)

1. Approval, or changes, for the storage recovery proposal.
2. Approval to push `feature/automotive-reality`, `feature/automotive-ultra-20261223` and `integration/studio-automotive-20261222` to the private remote, and to commit `tools/drone` on a branch.
3. Whether an external drive is available or can be bought.
4. The exact iPhone model, and the Autel Explorer app and remote-controller versions.
5. Any original farm footage straight from the drone's card (not sent through a messaging app), with flight logs if they exist.
6. Any known measurements at El Hoyo or the farm (pitch dimensions, a wall length, a surveyed point).
