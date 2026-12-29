# Farm Sector 01: Phase II, object-centric reconstruction

Status on 2026-12-28. Phase I is unchanged and still served; Phase II is a separate workspace, scene and viewer.

| | Phase I | Phase II |
|---|---|---|
| Viewer | http://127.0.0.1:8795/ (`flint-spatial-studio`) | http://127.0.0.1:8796/ (`flint-spatial-studio2`) |
| Scene | `<capture>/scene` | `<capture>/phase2/scene` |
| Code | `tools/spatial/*.py`, `tools/spatial/studio/` | `tools/spatial/phase2/`, `tools/spatial/studio2/` |
| Git | tag `spatial-phase-1` | branch `feature/spatial-twin-20261225` |

`<capture>` is `/home/user/FlintProjects/farm-sector-01/capture-2026-12-28`. The originals (90 JPG, 2 MP4 ignored) are untouched in `/home/user/FlintCaptures/farm-sector-01/capture-2026-12-28/originals/mark-ii/`. Nothing from Phase I was deleted or overwritten; every Phase II attempt is kept under `<capture>/phase2/`.

From the MacBook, forward both ports and open the Phase II viewer; its "Compare with Phase I" button shows both side by side:

```
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8795:127.0.0.1:8795 -L 127.0.0.1:8796:127.0.0.1:8796 user@100.73.237.104
```

## 1. What changed, in one table

| | Phase I | Phase II |
|---|---|---|
| Photographs in one connected model | 40 (24 low-oblique in a separate model, joined by GPS) | 65 of the 72 field photographs, nadir and oblique together |
| Sparse points / reprojection error | 0.99 px | 423,751 points, 0.76 px |
| Dense points in the mapped area | 5,424,806 | 6,921,023 |
| Detection | green regions in the orthophoto | Grounding DINO on every original photograph at full resolution, associated across views, plus the orthophoto |
| Probable lemon trees | 68 (lattice only) | 87: 75 on the lattice (32 of them confirmed from several directions), 12 off the lattice with multi-view, basin and size evidence |
| Unclassified small plants | 120 | 150 (15 confirmed from several directions) |
| Objects with geometry of their own | 0 (every object was a share of the global cloud) | 3: round tank, IBC tote, camera pole |
| Objects drawn with their own pixels from the photographs | 0 | 98 plants (240 cut-outs) and the three objects above |
| Camera pole | absent | entity `POLE-001`, about 5.5 m, column plus camera arm and solar panel |
| Points owned by entities | 49,448 | 158,813 global, plus the object reconstructions |
| What hiding an object removes | its global points; its picture stayed in the orthophoto footprint only | its geometry, cut-outs, global points, orthophoto footprint and the orthophoto pixels where the photograph painted it on the ground |
| Viewer frame rate, overview, headless Chrome on the GB10 | 60 fps (3 draw calls) | 60 fps (100 draw calls) |

Of the 209 Phase I leaf entities, 165 keep their UUID and code in Phase II. 44 were not found again (4 lemon trees, 39 small plants, 1 shrub); they stay in the database marked as such. Of the 68 Phase I lemon trees, 54 are still probable lemon trees, 10 are now unclassified and 4 were not found. Of the 120 Phase I unclassified plants, 21 are now probable lemon trees. Codes never change, so an entity called `PLANT-048` can now be a probable lemon tree.

## 2. Why Phase I looked flat

1. The oblique photographs were not in the model. Only near-nadir photographs were connected, so nothing was ever seen from the side. Phase II joins them with learned matching (ALIKED + LightGlue found 546 matches between a nadir and an oblique photograph where SIFT found none) and pose-guided ground tie points.
2. Standing objects were drawn as part of the terrain picture. The orthophoto paints a pole or a tank wall onto the ground (relief displacement), and the "object" was a handful of points above it.
3. Plants were a few dozen points each. A 1 m sapling seen from 60 to 240 m straight above has no side.
4. The surface was points and one draped photograph; there was no per-object representation to look at from the ground.

Phase II does not add lighting, shadows or stock models to hide this. Where there is still no geometry, the viewer says so.

## 3. Pipeline (all reusable, nothing farm-specific in the repository)

| Step | Tool | Notes |
|---|---|---|
| Learned matching | `phase2/match_learned.py`, `combine_features.py` | ALIKED 8192 keypoints at 3072 px + LightGlue, merged with SIFT, imported into COLMAP |
| Pose-guided ties | `phase2/regional_match.py`, `crop_match.py`, `add_regional.py` | ground-rectified patches at 1.2 cm; keypoints shared across pairs so tracks are multi-view |
| Detection on originals | `phase2/detect_views.py` | Grounding DINO on overlapping full-resolution tiles (800 px tiles for the low photographs), never on a downsampled photograph |
| Multi-view association | `phase2/associate_views.py` | detections cast onto the terrain and clustered |
| Instance masks and triangulation | `phase2/instance_views.py` | detector box prompts SAM 2.1 on an undistorted full-resolution crop; the rays through the foot of each mask must meet |
| Object crops and masks | `phase2/object_views.py`, `object_sheet.py` | exact intrinsics per crop; contact sheet per object |
| Object stereo | `phase2/object_stereo.py` | COLMAP patch-match on the object's own crops, sources chosen for this object (triangulation angle 6° or more), fusion inside its masks |
| Silhouette volume | `phase2/object_hull.py` | voxel carving; surface no photograph saw is marked |
| Symmetry fit | `phase2/object_revolve.py` | body of revolution from silhouettes; the inferred part is a separate cloud |
| Validation | `phase2/object_render.py` | renders the result at the source cameras and at new angles; silhouette IoU, colour error, held-out photograph |
| Scene | `phase2/prepare_scene.py`, `build_scene.py`, `phase2/scene_spec.py`, `phase2/build_phase2.py`, `phase2/relief_owner.py` | identities carried over; lemon evidence; per-object assets; displaced orthophoto pixels assigned to their object |
| Refinement | `phase2/refine_object.py` | reruns one object with more photographs as a new version of that entity |
| Capture plan | `phase2/capture_plan.py` | per-object plan from the scene's own coverage data |

Models: `IDEA-Research/grounding-dino-base` and `facebook/sam2.1-hiera-large` (1.8 GB together, in `/home/user/FlintProjects/models/hf`); ALIKED and LightGlue weights were already on the machine. Python environment for them: `/home/user/.local/share/flint-spatial-env` (6.0 GB). The automotive pipeline was read for its structure (per-object views, masks, fusion, validation renders); none of its models or measured-depth steps were reused, because it depends on ARKit depth that a drone photograph does not have. No automotive file or service was touched.

Gaussian splatting was not attempted in this session. Brush exists on the machine only as a debug build in the automotive lab and `gsplat` is not installed. It remains the next candidate for the photorealistic layer once closer photographs exist; it would not have changed the geometry results below.

## 4. Benchmark results

Each object has a contact sheet, masks, the reconstruction, renders beside its photographs and renders from new angles under `<capture>/phase2/objects-2/<CODE>/`, and the same evidence in the viewer's "Object reconstruction" panel.

| Object | Photographs | Result | Check | Verdict |
|---|---|---|---|---|
| IBC tote `IRRIG-002` (tank 2) | 22, largest unseen sector 119° | object stereo: 16,474 points inside its box (Phase I owned 1,522) with cage bars and valve | held-out photograph MAX_0102: silhouette IoU 0.82, 89 % of its mask covered | reconstructed; faces on the unseen side missing |
| Round tank `IRRIG-001` (tank 1) | 14 (5 side views from one standpoint, 4 nadir) | stereo found 1,757 points (plain wall), so the shape is a body of revolution fitted to silhouettes: 1.82 m tall, 1.70 m across | agreement with its photographs: median silhouette IoU 0.79; no held-out check (every photograph was used) | reconstructed with a stated symmetry assumption; 35 % of the surface is inferred and drawn as such |
| Camera pole `POLE-001` | 14, largest unseen sector 218° | volume carved from silhouettes: column (6,000 surface points) and camera arm with solar panel (15,619); about 5.5 m; stereo found 1,308 points | column: median silhouette IoU 0.62; stereo points on held-out MAX_0102: 0.31 | recognisable and upright; width overestimated; far side marked unseen |
| Young lemon trees, five | 8 to 18 each | object stereo: 181 to 1,972 points including ground; three keep 80 to 764 points on the plant after clipping, two failed | held-out silhouette IoU 0.03 to 0.27 | **not** independently reconstructed in 3D. Drawn with their own pixels from the photographs (flat cut-outs) and a position and height from intersecting sight lines |
| Mature tree `TREE-002` | 12 | object stereo failed: 3,417 points that do not follow the canopy (IoU 0.01) | - | **not** independently reconstructed. Drawn from its share of the global cloud, now 7,697 points (305 in Phase I) |
| Young tree beside the tank `SHRUB-002` | 14 | object stereo: 1,003 points on the tree (IoU 0.11) | held-out IoU 0.11 | weak; shown as sparse points beside its 1,796 global points |

The two owner-referenced tanks are taken to be the round tank and the IBC tote. No other tank stands inside the mapped area; a third tank is visible on the neighbouring property and was left out. If the owner means a different object, that is a correction to make in the viewer.

Dimensions are relative: scale comes from drone GPS (fit 1.23 m mean), with no RTK, no ground control and no tape check. Nothing here is survey-grade.

### Plants at scale

- 630 plant-like detector instances; 407 appear in two or more photographs.
- 365 received masks. For 151 the sight lines come from different enough directions to intersect; for 85 three or more lines meet within 0.4 m (median residual 0.09 m, median height 1.05 m). Those 85 are the plants confirmed as consistent objects from several directions.
- 108 scene plants are tied to an instance; 98 have usable cut-outs (240 in total). Masks much larger than the detector box or mostly not green are refused.
- 13 plants that the orthophoto missed were added because several photographs agree on them. None was created at an empty lattice position; the 5 "possible missing positions" remain suggestions only.
- No plant has a 3D surface of its own. The cut-out is a real crop of a real photograph, shown from the nearest photographed direction; the viewer states the angular gap and hides cut-outs when looking from above, where only the global points are true.

### Inventory

| | Count | State |
|---|---|---|
| Reconstructed with own geometry | 3 | round tank, IBC tote, camera pole |
| Drawn with own pixels, position and size triangulated | 59 plants | 32 lattice lemons, 12 off-lattice lemons, 15 unclassified |
| Drawn with own pixels from one direction | 39 plants | not confirmed from a second direction |
| Share of the global cloud only | 139 plants, 7 trees, 4 shrubs, 1 ground vegetation | trees and shrubs keep their canopy off the terrain; trunks and undersides unseen |
| Detected and placed, not reconstructed | 7 objects, 1 vehicle | tyres and containers, water jugs, two small grey objects (unidentified), ash pile, burnt patch, landing pad; the car under the trees |
| Annotated lines, no 3D | 5 | two hose lines, two tracks, one gully. A hose is 1 to 3 pixels wide in these photographs |
| Deliberately not modelled | 3 people seated by the car | transient |
| Detector classes with no reliable instance | fence posts and trunks along the west edge | seen in 4 to 7 photographs each, mixed with tree trunks; unresolved |
| Not found again from Phase I | 44 | kept, marked |

161 of 265 current entities are flagged as needing more capture.

## 5. Viewer (Phase II)

- Rendering modes: photorealistic, geometric, semantic instances (one colour per instance on terrain, points and objects), original capture (the photograph-derived surface with no object layers).
- Object inspection: select an object, "Inspect object". Only that object remains, on a neutral stage, with marks for the directions it was photographed from; each representation can be switched on and off. Surface never seen is stippled.
- Ownership: an entity owns its geometry, cut-outs, global points, orthophoto footprint and its relief-displaced orthophoto pixels (79.7 m² in total across 98 objects). Hiding, isolating, moving or rotating acts on all of them. The ground shown in its place is inferred and hatched. Shadows are not objects and stay in the terrain.
- Phase I beside Phase II, walking and aerial navigation, measurement and non-destructive proposals work as in Phase I.

## 6. Refinement with more photographs

`refine_object.py` reruns crops, masks, stereo and validation for one entity and publishes the result as the next version of that entity; earlier versions and files remain. Demonstrated on a copy of the scene (`<capture>/phase2/refine-demo/`) with the tote, same entity and UUID throughout:

| Version | Photographs | Stereo points on the object | Median silhouette IoU |
|---|---|---|---|
| 3, "first visit" | 7 | 494 | 0.08 |
| 4, "second visit" | 22 | 18,544 | 0.56 |

Both runs see the same 241° of the circle; the gain comes from more photographs per side, which is what stereo needs. This demonstrates the mechanism with photographs of one session; it is not evidence about a real second visit.

Limit: photographs from a later session must first be registered into the model. That step (matching against the existing model and COLMAP `image_registrator`) is not automated yet.

## 7. Time and resources

ThinkStation PGX, NVIDIA GB10. Wall-clock, several jobs shared the GPU.

| Job | Time |
|---|---|
| Learned matching, all pairs | 1 min |
| Detection on 90 originals | 25 min |
| Ground tie points | 5 min |
| Mapping, 65 photographs | 14 min |
| Dense reconstruction at 3200 px | 77 min (GPU shared) |
| Masks and triangulation for 407 instances | 10 min |
| Object stereo, 10 benchmark objects | 39 min (GPU shared) |
| Rasters, scene, assets, capture plan | under 2 min |

Storage: `<capture>/phase2` is 31 GB including every kept attempt; the Phase II scene assets are 93 MB (Phase I: 58 MB). 101 GB were free afterwards.

## 8. What is still not achieved

- No independent 3D reconstruction of any lemon tree or mature tree. The photographs are from 18 to 77 m; a sapling is 100 to 350 pixels tall and its leaves do not match between views. This needs the low flight in the capture plan.
- No watertight meshes and no textured surfaces: object geometry is coloured points.
- No Gaussian splats.
- The walking view is better for objects and plants (they stand up, with real pixels) but the ground is still one draped photograph and looks smeared at eye level.
- Terrain observed directly: 58 % of the mapped area (Phase I: 65 %; the Phase II area is larger and its masks stricter).
- No measurement has been validated against a tape.

## 9. Reproduce

```
# after the reconstruction products exist under <capture>/phase2
bash <capture>/phase2/build-phase2-scene.sh        # moves the previous scene aside, rebuilds it
python -B tools/spatial/test_phase2.py              # unit checks, no GPU
node tools/spatial/studio2/test_phase2.mjs http://127.0.0.1:8796/ <folder>   # headless viewer checks
```

The targeted capture plan is in [FARM_SECTOR_01_CAPTURE_PLAN.md](FARM_SECTOR_01_CAPTURE_PLAN.md).
